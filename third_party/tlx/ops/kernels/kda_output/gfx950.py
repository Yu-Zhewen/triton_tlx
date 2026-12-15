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

"""Kimi K3.1 gated KDA output projection for six TP8 verification rows.

Adapted from LightSeek TokenSpeed 1a720269a766, tokenspeed-kernel-amd/python/
tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/gemv.py, function
gluon_gated_norm_gemv_tile_gfx950. The result is a local BF16 partial.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx

# The [head, row, channel] tile assigns one wave to a head, 16 lanes
# to a row and eight channels to a lane. The [head, channel, output]
# weight tile likewise loads adjacent 16-byte vectors along the channels.
_HEAD = tlx.layout(shape=((16, 4, 4), (8, 2)), stride=((8, 128, 1024), (1, 512)))
_W32 = tlx.layout(shape=((16, 4, 4), (8, 8)), stride=((256, 1, 4096), (32, 4)))


@triton.jit
def _tlx_kda_output(X, Gate, Gain, W, Out, stride_g: tl.constexpr):
    tile = tl.program_id(0)
    mma: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                            warps_per_cta=[4, 1, 1])
    al: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    bl: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    hl: tl.constexpr = _HEAD
    wl: tl.constexpr = _W32
    wave = tl.reshape(tl.arange(0, 4), (4, 1, 1))
    row = tl.reshape(tl.minimum(tl.arange(0, 8), 5), (1, 8, 1))
    d = tl.arange(0, 128)
    hd = wave * 128 + tl.reshape(d, (1, 1, 128))
    xo = tlx.require_layout(row * 1536 + hd, hl)
    go = tlx.require_layout(row * stride_g + hd, hl)
    xs = ()
    gates = ()
    for i in tl.static_range(3):
        xs += (tlx.buffer_load(X + i * 512, xo, contiguity=8), )
        gates += (tlx.buffer_load(Gate + i * 512, go, contiguity=8), )
    gain = tl.load(Gain + d).to(tl.float32)

    k = wave * 128 + tl.reshape(d, (1, 128, 1))
    col = tl.arange(0, 32)
    offsets = tlx.require_layout(tl.reshape(col, (1, 1, 32)) * 1536 + k, wl)
    tlx.amd_sched_barrier()
    weights = ()
    for i in tl.static_range(3):
        base = W + tile * (32 * 1536) + i * 512
        weights += (tlx.buffer_load(base, offsets, cache=".cg", contiguity=8), )
    tlx.amd_sched_barrier()

    # Four heads per K step, 12 total. Round each gated head to BF16
    # before the dot. The MFMA rows 8:16 feed no stored output.
    pad: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[128, 8]], [4, 16, 128], order=[2, 1, 0])
    heads = tlx.local_alloc((4, 16, 128), tl.bfloat16, 3, layout=pad)
    for step in tl.static_range(3):
        x = xs[step].to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=2) / 128.0 + 1e-5)
        norm = x * tl.reshape(inv, (4, 8, 1)) * tl.reshape(gain, (1, 1, 128))
        gated = norm * tl.sigmoid(gates[step].to(tl.float32))
        buf = tlx.local_view(heads, step)
        tlx.local_store(tlx.local_slice(buf, [0, 0, 0], [4, 8, 128]), gated.to(tl.bfloat16))
    tl.debug_barrier()
    acc = tlx.zeros((4, 16, 32), tl.float32, layout=mma)
    for step in tl.static_range(3):
        lhs = tlx.local_load(tlx.local_view(heads, step), layout=al)
        rhs = tlx.require_layout(weights[step], bl, pin=False)
        acc = tl.dot(lhs, rhs, acc=acc, allow_tf32=False, out_dtype=tl.float32)
    result = tl.sum(tlx.release_layout(acc), axis=0)
    m = tl.arange(0, 16)
    tl.store(Out + m[:, None] * 7168 + tile * 32 + col[None, :], result.to(tl.bfloat16),
             mask=m[:, None] < 6)


def kda_output(x, gate, gain, weight, *, out):
    """Compute the local KDA projection. The caller retains ownership of TP reduction.

    X and gate are BF16 [6, 1536] with twelve heads of width 128. X is
    contiguous. The gate is a row-major view of unactivated gate logits.
    The contiguous 128-channel gain may be BF16 or FP32. Epsilon is 1e-5.
    Weight is contiguous BF16 [7168, 1536]. Out must be a separate
    contiguous BF16 [6, 7168] buffer on the same GPU.
    """
    if not x.is_cuda:
        raise ValueError("Expected a gfx950 device")
    if not (x.is_contiguous() and gate.shape == (6, 1536) and gate.stride(1) == 1 and 1536 <= gate.stride(0) <= 65536
            and gate.stride(0) % 8 == 0 and gain.shape == (128, ) and gain.is_contiguous()
            and gain.dtype in (torch.bfloat16, torch.float32) and gain.device == x.device):
        raise ValueError("Expected a row-aligned gate with 12 heads and a 128-element RMSNorm gain")
    for t, shape in ((x, (6, 1536)), (gate, (6, 1536)), (weight, (7168, 1536)), (out, (6, 7168))):
        if (t.shape != shape or t.dtype != torch.bfloat16 or t.device != x.device or t.data_ptr() % 16
                or (t is not gate and not t.is_contiguous())):
            raise ValueError(f"Expected a 16-byte aligned BF16 tensor of shape {shape}")
    start = out.data_ptr()
    end = start + out.numel() * out.element_size()
    for tensor in (x, gate, gain, weight):
        span = tensor.numel() if tensor is not gate else 5 * gate.stride(0) + 1536
        if tensor.data_ptr() < end and start < tensor.data_ptr() + span * tensor.element_size():
            raise ValueError("out must not overlap the inputs")
    with torch.cuda.device(x.device):
        _tlx_kda_output[(224, )](x, gate, gain, weight, out, gate.stride(0), num_warps=4, num_stages=1)
    return out
