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
attention/dsa/sparse_mla.py. Bounded rows let one workgroup keep the keys on
chip and resolve the radix digits without a global histogram or scratch space.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx


@triton.jit
def _digit_cut(digit, live, need, BINS: tl.constexpr):
    counts = tl.histogram(digit, BINS, mask=live)
    end = tl.cumsum(counts, 0, reverse=True)
    above = end - counts
    # Exactly one bin straddles the requested rank. Pack the digit, a flag
    # for taking the entire bin, and its requested count into one reduction.
    hit = (above < need) & (end >= need)
    choice = (tl.arange(0, BINS) << 16) | ((end == need).to(tl.int32) << 15) | (need - above)
    answer = tl.sum(tl.where(hit, choice, 0), 0)
    return answer >> 16, answer & 32767, (answer & 32768) != 0


@triton.jit
def _next_digit(keys, valid, prefix, need, SHIFT: tl.constexpr):
    live = valid & ((keys >> (SHIFT + 6)) == prefix)
    digit, left, full = _digit_cut((keys >> SHIFT) & 63, live, need, 64)
    return (prefix << 6) | digit, left, full


@triton.jit
def _tlx_mla_index_topk(Scores, Lengths, Pages, Out, stride, width):
    row = tl.program_id(0)
    dst = Out + row * 2048
    length = tl.load(Lengths + row)
    # Keep graph replay memory-safe even if a prefix exceeds the input view.
    n = tl.where((length >= 0) & (length <= width), length, 0)
    if n <= 2048:
        k = tl.arange(0, 2048)
        tl.store(dst + k, tlx.buffer_load(Pages, k, mask=k < n, other=-1))
        return

    col = tl.arange(0, 8192)
    valid = col < n
    scores = tlx.buffer_load(Scores + row * stride, col, mask=valid, other=0.)
    # A signed int32 key with the FP32 order, including -0 before +0.
    bits = scores.to(tl.int32, bitcast=True)
    keys = bits ^ tl.where(bits < 0, 0x7fffffff, 0)
    first, left, _ = _digit_cut((keys >> 24) + 128, valid, 2048, 256)
    prefix, left, _ = _next_digit(keys, valid, first - 128, left, 18)
    coarse, left, full = _next_digit(keys, valid, prefix, left, 12)
    if full:
        # All members of this prefix survive, regardless of their low bits.
        boundary = coarse << 12
        take = 0
    else:
        finer, left, _ = _next_digit(keys, valid, coarse, left, 6)
        boundary, take, _ = _next_digit(keys, valid, finer, left, 0)

    above = valid & ((keys > boundary) | (full & (keys == boundary)))
    equal = valid & (keys == boundary) & (take != 0)
    # Count both classes in a single prefix scan. Neither count exceeds
    # 8192, so they fit independently. Exact ties favor the earliest columns.
    packed = above.to(tl.int32) | (equal.to(tl.int32) << 16)
    ranks = tl.cumsum(packed, 0) - packed
    tie_rank = ranks >> 16
    keep = above | (equal & (tie_rank < take))
    position = tl.where(above, ranks & 65535, 2048 - take + tie_rank)
    slots = tlx.buffer_load(Pages, col, mask=keep, other=-1)
    tl.store(dst + position, slots, mask=keep)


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
                                 num_warps=8, num_stages=1)
    return out
