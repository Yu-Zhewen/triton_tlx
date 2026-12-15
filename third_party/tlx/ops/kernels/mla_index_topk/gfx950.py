# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Exact top-2048 physical slot selection for six causal MLA queries on gfx950.

Adapted from the Gluon histogram and select algorithm in LightSeek TokenSpeed
1a720269a766, tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/
attention/dsa/sparse_mla.py. Each workgroup ranks a bounded set of candidates
in its own output row. An exact radix fallback handles larger buckets.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx


@triton.jit
def _bucket(src, scores):
    # Two coalesced samples estimate the center and spread of the scores.
    # All selecting rows have >2048 entries. Cap extreme samples to keep
    # the reductions finite. The estimate affects work, never eligibility.
    j = tl.arange(0, 64)
    a = tlx.buffer_load(src, j + 64)
    b = tlx.buffer_load(src, j + 128)
    a = tl.where(tl.abs(a) < 1.e30, a, 0.)
    b = tl.where(tl.abs(b) < 1.e30, b, 0.)
    center = tl.sum(a + b, 0) * 0.0078125
    spread = tl.sum(tl.abs(a - b), 0) * 0.015625
    scale = 80. / tl.maximum(spread, 1.e-20)
    # Positive scale and clamping preserve order. Place signed NaNs in the
    # extreme bins so the partition also respects the ordered FP32 bits.
    norm = (scores - center) * scale + 32.
    digit = tl.maximum(0., tl.minimum(63., norm)).to(tl.int32)
    return tl.where(scores != scores, tl.where(scores.to(tl.int32, bitcast=True) < 0, 0, 63), digit)


@triton.jit
def _cut(digit, live, need, BINS: tl.constexpr):
    hist = tl.histogram(digit, BINS, mask=live)
    end = tl.cumsum(hist, 0, reverse=True)
    above = end - hist
    # One bin straddles the rank. Pack its ID, size (65 means overflow)
    # and requested count (1..2048) in one reduction.
    hit = (above < need) & (end >= need)
    choice = (tl.arange(0, BINS) << 19) | (tl.minimum(hist, 65) << 12) | (need - above)
    packed = tl.sum(tl.where(hit, choice, 0), 0)
    return packed >> 19, (packed >> 12) & 127, packed & 4095


@triton.jit
def _exact_cut(keys, valid):
    # Discard the coarse partition and resolve all 32 ordered bits.
    first, _, need = _cut((keys >> 24) + 128, valid, 2048, 256)
    prefix = first - 128
    for shift in tl.static_range(18, -1, -6):
        live = valid & ((keys >> (shift + 6)) == prefix)
        digit, _, need = _cut((keys >> shift) & 63, live, need, 64)
        prefix = (prefix << 6) | digit
    return prefix, need


@triton.jit
def _rank_small(dst, keys, slots, above, equal, ranks, count, take):
    # The CTA exclusively owns this output row. Its first 128 words hold
    # at most 64 keys and their slots until every wave has reloaded them.
    rank = ranks >> 16
    tl.store(dst + rank, keys, mask=equal)
    tl.store(dst + 64 + rank, slots, mask=equal)
    tl.debug_barrier()
    j = tl.arange(0, 64)
    live = j < count
    key = tl.load(dst + j, mask=live, other=0)
    selected = tl.load(dst + 64 + j, mask=live, other=0)
    tl.debug_barrier()
    tl.store(dst + (ranks & 65535), slots, mask=above)
    # Compaction preserves column order, so j breaks exact ties.
    better = (key[None, :] > key[:, None]) | ((key[None, :] == key[:, None]) & (j[None, :] < j[:, None]))
    pos = tl.sum((better & live[None, :]).to(tl.int32), 1)
    tl.store(dst + (2048 - take) + pos, selected, mask=live & (pos < take))


@triton.jit
def _tlx_mla_index_topk(Scores, Lengths, Pages, Out, stride, width, FULL: tl.constexpr):
    row = tl.program_id(0)
    src = Scores + row * stride
    dst = Out + row * 2048
    length = tl.load(Lengths + row)
    n = tl.where((length >= 0) & (length <= width), length, 0)
    if n <= 2048:
        k = tl.arange(0, 2048)
        tl.store(dst + k, tlx.buffer_load(Pages, k, mask=k < n, other=-1))
        return

    col = tl.arange(0, 8192)
    valid = col < n
    if FULL:
        scores = tlx.buffer_load(src, col)
        slots = tlx.buffer_load(Pages, col)
    else:
        scores = tlx.buffer_load(src, col, mask=valid, other=0.)
        slots = tlx.buffer_load(Pages, col, mask=valid, other=-1)
    bits = scores.to(tl.int32, bitcast=True)
    keys = bits ^ tl.where(bits < 0, 0x7fffffff, 0)
    digit = _bucket(src, scores)
    cut, count, take = _cut(digit, valid, 2048, 64)
    above = valid & (digit > cut)
    equal = valid & (digit == cut)
    if count > 64:
        # A constant bucket is already an exact tie. A mixed bucket of
        # arbitrary size needs a fresh cutoff from the original scores.
        low = tl.min(tl.where(equal, keys, 2147483647), 0)
        high = tl.max(tl.where(equal, keys, -2147483648), 0)
        if low != high:
            boundary, take = _exact_cut(keys, valid)
            above = valid & (keys > boundary)
            equal = valid & (keys == boundary)

    # One exclusive scan ranks both classes. Counts cannot exceed 8192.
    flags = above.to(tl.int32) | (equal.to(tl.int32) << 16)
    ranks = tl.cumsum(flags, 0) - flags
    if count <= 64:
        _rank_small(dst, keys, slots, above, equal, ranks, count, take)
    else:
        tie = ranks >> 16
        pos = tl.where(above, ranks & 65535, 2048 - take + tie)
        tl.store(dst + pos, slots, mask=above | (equal & (tie < take)))


def mla_index_topk(scores, lengths, pages, *, out):
    """Select physical slots for one request with six causal query rows.

    Scores are FP32 [6, N], 1 <= N <= 8192. Lengths are int32 [6], one
    exclusive end per row, already expanded for causality. Pages are int32
    [1, M] with M >= N. The input rows have unit inner stride. Output must
    be a separate contiguous int32 [6, 2048] buffer on the same GPU.

    Each output row contains the selected slots in unspecified order. Short
    rows retain input order and are padded with -1. An out-of-range length
    yields a fully padded row. Equal keys favor smaller column indices.
    """
    if not (
        scores.is_cuda and scores.ndim == pages.ndim == 2 and scores.shape[0] == 6
        and 1 <= scores.shape[1] <= 8192 and scores.shape[1] <= scores.stride(0) < (1 << 28)
        and pages.shape[0] == 1 and pages.shape[1] >= scores.shape[1]
        and scores.stride(1) == pages.stride(1) == 1
        and lengths.shape == (6, ) and lengths.is_contiguous()
        and out.shape == (6, 2048) and out.is_contiguous()
        and scores.dtype == torch.float32 and lengths.dtype == pages.dtype == out.dtype == torch.int32
        and all(t.device == scores.device for t in (lengths, pages, out))
    ):
        raise ValueError("Expected six bounded FP32 score rows, int32 lengths, one page table and int32 output")
    with torch.cuda.device(scores.device):
        _tlx_mla_index_topk[(6, )](scores, lengths, pages, out, scores.stride(0), scores.shape[1],
                                  FULL=scores.shape[1] == 8192, num_warps=8, num_stages=1)
    return out
