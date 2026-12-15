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

"""Causal six-token MLA window verification on gfx950.

Adapted from LightSeek TokenSpeed 1a720269a766, tokenspeed-kernel/python/
tokenspeed_kernel/ops/attention/mla/_triton/window_decode.py. Unlike that
operator, only the committed prefix is quantized. The six new rows stay in
BF16 and their causal suffix is evaluated while merging the partials.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx


@triton.jit
def _tlx_mla_window_split(Q, Cache, Indptr, Index, Partial, Lse, scale, stride_q, stride_h, stride_cache,
                          SPLITS: tl.constexpr, TILE: tl.constexpr, WARPS: tl.constexpr):
    row = tl.program_id(0)
    split = tl.program_id(1)
    seq = row // 6
    begin = tl.load(Indptr + seq)
    end = tl.load(Indptr + seq + 1)
    # Every successive query drops one more committed token on a full window.
    left = tl.maximum(begin, end - 1023 + row % 6)
    first = left + split * (1024 // SPLITS)
    h = tl.arange(0, 16)
    d = tl.arange(0, 512)
    r = tl.arange(0, 64)
    slot = (row * SPLITS + split) * 12 + h
    if first >= end:
        tl.store(Lse + slot, -float("inf"), h < 12)
        return

    mfma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 32], True, [1, WARPS])
    lhs: tl.constexpr = tlx.dot_operand_layout(0, mfma, k_width=8)
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mfma, k_width=8)
    q_ptr = Q + row * stride_q + h[:, None] * stride_h
    q = tlx.require_layout(tl.load(q_ptr + d[None, :], h[:, None] < 12, 0.), lhs)
    rope = tlx.require_layout(tl.load(q_ptr + 512 + r[None, :], h[:, None] < 12, 0.), lhs)
    peak = tl.full((16,), -float("inf"), tl.float32)
    denom = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, 512), tl.float32)
    for chunk in tl.static_range(0, 1024 // SPLITS, TILE):
        n = first + chunk + tl.arange(0, TILE)
        # Promote before multiplying: an FP8 pool can be larger than 2 GiB.
        addr = tl.load(Index + n, n < end, 0).to(tl.int64) * stride_cache
        latent = tl.load(Cache + addr[:, None] + d[None, :], n[:, None] < end, 0.).to(tl.bfloat16)
        pos = tl.load(Cache + addr[:, None] + 512 + r[None, :], n[:, None] < end, 0.).to(tl.bfloat16)
        dots = tlx.zeros((16, TILE), tl.float32, layout=mfma)
        dots = tl.dot(q, tlx.require_layout(tl.trans(latent), rhs), acc=dots)
        dots = tl.dot(rope, tlx.require_layout(tl.trans(pos), rhs), acc=dots)
        logits = tl.where(n[None, :] < end, tlx.release_layout(dots) * scale, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, 1))
        alpha = tl.exp2(peak - new_peak)
        p = tl.exp2(logits - new_peak[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        # In MLA the unrotated key channels are also the cached values.
        pv = tl.dot(tlx.require_layout(p.to(tl.bfloat16), lhs), tlx.require_layout(latent, rhs),
                    acc=tlx.zeros((16, 512), tl.float32, layout=mfma))
        acc = acc * alpha[:, None] + tlx.release_layout(pv)
        peak = new_peak

    tl.store(Partial + slot[:, None] * 512 + d[None, :], acc / denom[:, None], h[:, None] < 12)
    tl.store(Lse + slot, peak + tl.log2(denom), h < 12)


@triton.jit
def _tlx_mla_window_combine(Q, K, V, Partial, Lse, Out, scale, stride_q, stride_h, stride_k, stride_v,
                            stride_o, stride_oh, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, 512)
    r = tl.arange(0, 64)
    local = tl.arange(0, 8)
    draft = row // 6 * 6 + local
    valid = local <= row % 6
    slot = (row * SPLITS + s) * 12 + head
    lse = tl.load(Lse + slot)
    q = Q + row * stride_q + head * stride_h
    qk = tl.sum(tl.load(q + d)[None, :].to(tl.float32) *
                tlx.buffer_load(K, draft[:, None] * stride_k + d[None, :], mask=valid[:, None], other=0.).to(tl.float32), 1)
    qr = tl.sum(tl.load(q + 512 + r)[None, :].to(tl.float32) *
                tlx.buffer_load(K, draft[:, None] * stride_k + 512 + r[None, :], mask=valid[:, None], other=0.).to(tl.float32), 1)
    logits = tl.where(valid, (qk + qr) * scale, -float("inf"))
    peak = tl.maximum(tl.max(lse, 0), tl.max(logits, 0))
    p = tl.exp2(lse - peak)
    w = tl.exp2(logits - peak)
    # An empty prefix need only write -inf in stage one. Never load stale partials.
    parts = tl.load(Partial + slot[:, None] * 512 + d[None, :], lse[:, None] != -float("inf"), 0.)
    values = tlx.buffer_load(V, draft[:, None] * stride_v + d[None, :], mask=valid[:, None], other=0.)
    num = tl.sum(parts.to(tl.float32) * p[:, None], 0) + tl.sum(values.to(tl.float32) * w[:, None], 0)
    tl.store(Out + row * stride_o + head * stride_oh + d, num / (tl.sum(p, 0) + tl.sum(w, 0)))


def mla_window_verify(q, k, v, cache, indptr, indices, *, scale, out):
    """Verify six packed causal draft rows per sequence. Forward only.

    Q is BF16 [6B, 12, 576], K/V are BF16 [6B, 1, 576/512]. Cache is
    E4M3 [slots, 1, 576]. Its first 512 channels store the latent values.
    Indptr and indices describe valid prefix slots in chronological order.
    The window contains at most 1023 predecessors plus the query itself.
    Writes BF16 [6B, 12, 512] into out. Requires unit channel strides.
    """
    rows = q.shape[0]
    if not (
        6 <= rows <= 384 and rows % 6 == 0 and q.shape == (rows, 12, 576)
        and k.shape == (rows, 1, 576) and v.shape == (rows, 1, 512)
        and out.shape == (rows, 12, 512) and cache.shape[1:] == (1, 576)
        and cache.dtype == torch.float8_e4m3fn and q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
        and indptr.shape == (rows // 6 + 1,) and indices.ndim == 1
        and indptr.dtype in (torch.int32, torch.int64) and indices.dtype in (torch.int32, torch.int64)
        and all(x.device == q.device and x.stride(-1) == 1 for x in (q, k, v, cache, indptr, indices, out))
        and q.is_cuda and all(x.stride(0) * rows < 2**30 for x in (q, k, v, out))
    ):
        raise ValueError("Expected a packed BF16 six-row MLA block with an indexed E4M3 prefix")
    # One 64-key tile per split for <= 4 requests. At larger batches,
    # halve the partial traffic and use two waves for each final merge.
    splits = 16 if rows <= 24 else 8
    merge_warps = 4 if rows <= 24 else 2
    partial = torch.empty((rows, splits, 12, 512), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((rows, splits, 12), dtype=torch.float32, device=q.device)
    log2_scale = scale * 1.4426950408889634
    _tlx_mla_window_split[(rows, splits)](
        q, cache, indptr, indices, partial, lse, log2_scale, q.stride(0), q.stride(1), cache.stride(0),
        splits, 64, 4, num_warps=4, num_stages=1)
    _tlx_mla_window_combine[(rows, 12)](
        q, k, v, partial, lse, out, log2_scale, q.stride(0), q.stride(1), k.stride(0), v.stride(0),
        out.stride(0), out.stride(1), splits, num_warps=merge_warps, num_stages=1)
    return out
