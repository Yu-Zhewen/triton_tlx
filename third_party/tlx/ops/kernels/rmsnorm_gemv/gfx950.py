# Copyright (c) 2026 LightSeek Foundation
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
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

"""Fused BF16 Q/KV RMSNorm and six-row stacked query projection on gfx950.

Adapted from LightSeek TokenSpeed 1a720269a766, tokenspeed-kernel-amd/python/
tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/gemv.py, function
gluon_rmsnorm_gemv_a16w16_gfx950. The fixed 6400 by 1536 projection
admits 200 full 32-column tiles with no weight padding or repacking.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx

# Each thread loads eight adjacent BF16 channels. For the [wave, K, N]
# weight tile, 16 adjacent lanes span the 128 K values of one column.
_Q_LAYOUT = tlx.layout(shape=((256, ), (8, 8)), stride=((8, ), (1, 2048)))
_W_LAYOUT = tlx.layout(shape=((16, 4, 4), (8, 8)), stride=((256, 1, 4096), (32, 4)))


@triton.jit
def _tlx_rmsnorm_gemv(Q, KV, QGain, KVGain, W, QNorm, KVNorm, Out, stride_q: tl.constexpr, stride_kv: tl.constexpr,
                      stride_kn: tl.constexpr):
    tile = tl.program_id(0)
    mma: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                            warps_per_cta=[4, 1, 1])
    al: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    bl: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    ql: tl.constexpr = _Q_LAYOUT
    wl: tl.constexpr = _W_LAYOUT

    # Load all queries before the larger weight stream. Repeat the last
    # valid row in the two spare slots to keep all K vectors contiguous.
    row = tl.arange(0, 8)
    d = tl.arange(0, 2048)
    ix = tlx.require_layout(tl.minimum(row, 5)[:, None] * stride_q + d[None, :], ql)
    q = tlx.buffer_load(Q, ix, mask=d[None, :] < 1536, other=0., contiguity=8)
    gain = tl.load(QGain + d, mask=d < 1536, other=0.)
    kd = tl.arange(0, 512)
    kv = tl.load(KV + tile * stride_kv + kd, mask=tile < 6, other=0.)
    kv_gain = tl.load(KVGain + kd)

    wave = tl.reshape(tl.arange(0, 4), (4, 1, 1))
    k = wave * 128 + tl.reshape(tl.arange(0, 128), (1, 128, 1))
    col = tl.arange(0, 32)
    offsets = tlx.require_layout(tl.reshape(col, (1, 1, 32)) * 1536 + k, wl)
    tlx.amd_sched_barrier()
    weights = ()
    for i in tl.static_range(3):
        base = W + tile * (32 * 1536) + i * 512
        weights += (tlx.buffer_load(base, offsets, cache=".cg", contiguity=8), )
    tlx.amd_sched_barrier()

    # All tiles use the same normalized Q. Only one stores it for the
    # caller. Each of the first six tiles also owns one complete KV row.
    x = q.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / 1536.0 + 1e-5)
    norm = (x * inv[:, None] * gain[None, :].to(tl.float32)).to(tl.bfloat16)
    if tile == 0:
        tl.store(QNorm + row[:, None] * 1536 + d[None, :], norm, mask=(row[:, None] < 6) & (d[None, :] < 1536))
    if tile < 6:
        z = kv.to(tl.float32)
        inv_kv = tl.rsqrt(tl.sum(z * z, axis=0) / 512.0 + 1e-5)
        tl.store(KVNorm + tile * stride_kn + kd, (z * inv_kv * kv_gain.to(tl.float32)).to(tl.bfloat16))

    # Stage [iteration * wave, token, K] with 16 bytes of row padding.
    # MFMA rows 8 through 15 never contribute to a stored output.
    pad: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[128, 8]], [16, 16, 128], order=[2, 1, 0])
    buf = tlx.local_view(tlx.local_alloc((16, 16, 128), tl.bfloat16, 1, layout=pad), 0)
    bands = tl.permute(tl.reshape(norm, (8, 16, 128)), (1, 0, 2))
    tlx.local_store(tlx.local_slice(buf, [0, 0, 0], [16, 8, 128]), bands)
    tl.debug_barrier()
    acc = tlx.zeros((4, 16, 32), tl.float32, layout=mma)
    for step in tl.static_range(3):
        lhs = tlx.local_load(tlx.local_slice(buf, [4 * step, 0, 0], [4, 16, 128]), layout=al)
        rhs = tlx.require_layout(weights[step], bl, pin=False)
        acc = tl.dot(lhs, rhs, acc=acc, allow_tf32=False, out_dtype=tl.float32)
    result = tl.sum(tlx.release_layout(acc), axis=0)
    m = tl.arange(0, 16)
    tl.store(Out + m[:, None] * 6400 + tile * 32 + col[None, :], result.to(tl.bfloat16), mask=m[:, None] < 6)


def rmsnorm_gemv(q, kv, q_gain, kv_gain, weight, *, q_norm, kv_norm, out):
    """Normalize six Q and KV rows and project normalized Q into 6400 channels.

    All tensors are BF16 and 16-byte aligned. Q [6, 1536] and KV [6, 512]
    have unit inner stride and 16-byte aligned rows. Gains [1536] and [512]
    and the row-major weight [6400, 1536] are contiguous. Epsilon is 1e-5.
    Both RMSNorm reductions and the projection accumulate in FP32. The
    normalized Q is rounded to BF16 before the projection.

    Pass separate contiguous buffers for q_norm [6, 1536], kv_norm [6, 512]
    and out [6, 6400]. For in-place KV normalization, pass kv itself as
    kv_norm. No other input/output or output/output overlap is supported.
    The return value is out.
    """
    if not q.is_cuda:
        raise ValueError("Expected BF16 tensors on a gfx950 device")
    for tensor, width in ((q, 1536), (kv, 512)):
        if (tensor.shape != (6, width) or tensor.stride(1) != 1 or tensor.stride(0) % 8
                or not width <= tensor.stride(0) <= (1 << 20)):
            raise ValueError("Expected six Q and KV rows with unit inner stride and 16-byte aligned rows")
    for tensor, shape in ((q_gain, (1536, )), (kv_gain, (512, )), (weight, (6400, 1536)), (q_norm, (6, 1536)),
                          (out, (6, 6400))):
        if tensor.shape != shape or not tensor.is_contiguous():
            raise ValueError(f"Expected a contiguous tensor of shape {shape}")
    if kv_norm is not kv and (kv_norm.shape != (6, 512) or not kv_norm.is_contiguous()):
        raise ValueError("Expected a contiguous KV output of shape (6, 512) or kv itself")
    tensors = (q, kv, q_gain, kv_gain, weight, q_norm, kv_norm, out)
    if any(t.device != q.device or t.dtype != torch.bfloat16 or t.data_ptr() % 16 for t in tensors):
        raise ValueError("Expected 16-byte aligned BF16 tensors on the same device")
    with torch.cuda.device(q.device):
        _tlx_rmsnorm_gemv[(200, )](*tensors, q.stride(0), kv.stride(0), kv_norm.stride(0), num_warps=4, num_stages=1)
    return out
