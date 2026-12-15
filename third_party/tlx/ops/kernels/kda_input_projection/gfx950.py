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

"""TP8 K3.1 KDA input projection with a direct A layout and coalesced B loads.

Adapted from LightSeek TokenSpeed at 1a720269a766, tokenspeed-kernel-amd/python/
tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/gemv.py, BF16 _mfma_tile, and
Triton-TLX 8d3671cf6921, third_party/tlx/ops/kernels/mm/gfx950.py.
This specialization uses the original contiguous weights, FP32 wave
partials and no global scratch. Output is a full row of 6288 BF16 values.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx

# Each wave reads 128 channels. X already has the lane mapping of the
# MFMA left operand. For W, neighboring lanes read neighboring vectors
# of eight contiguous elements, then switch to the right operand layout.
_X = tlx.layout(shape=((16, 4, 4), (8, 4)), stride=((128, 8, 2048), (1, 32)))
_W = tlx.layout(shape=((16, 4, 4), (8, 8)), stride=((256, 1, 4096), (32, 4)))


@triton.jit
def _tlx_kda_input_projection(X, W, Out):
    pid = tl.program_id(0)
    mma: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                            warps_per_cta=[4, 1, 1])
    al: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    bl: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    m = tl.arange(0, 16)
    n = tl.arange(0, 32)
    k = tl.arange(0, 128)
    wave = tl.reshape(tl.arange(0, 4), (4, 1, 1)) * 128
    rows = tl.reshape(tl.minimum(m, 5), (1, 16, 1))
    xoff = tlx.require_layout(rows * 7168 + wave + tl.reshape(k, (1, 1, 128)), _X)
    wk = wave + tl.reshape(k, (1, 128, 1))
    wn = tl.reshape(n, (1, 1, 32))
    woff = tlx.require_layout(wn * 7168 + wk, _W)
    # 25 live columns give 252 programs on a 256-CU accelerator.
    # Apply both the per-tile and last-tile masks to whole K vectors.
    usable = tlx.require_layout(((pid * 25 + wn) < 6288) & (wn < 25) & (wk < 512), _W)
    base = W + pid * (25 * 7168)
    acc = tlx.zeros((4, 16, 32), tl.float32, layout=mma)
    weights = ()
    xs = ()
    # Four waves cover 512 channels per step, with no K tail. Issue
    # the next loads before consuming the previous pair of operands.
    for i in tl.static_range(15):
        if i < 14:
            b = tlx.buffer_load(base + i * 512, woff, mask=usable, other=0., cache=".cg", contiguity=8)
            weights += (b, )
            xs += (tlx.buffer_load(X + i * 512, xoff, contiguity=8), )
        if i > 0:
            lhs = tlx.require_layout(xs[i - 1], al, pin=False)
            rhs = tlx.require_layout(weights[i - 1], bl, pin=False)
            acc = tl.dot(lhs, rhs, acc=acc, allow_tf32=False, out_dtype=tl.float32)

    result = tl.sum(tlx.release_layout(acc), axis=0)
    col = pid * 25 + n
    tl.store(Out + m[:, None] * 6288 + col[None, :], result.to(tl.bfloat16),
             mask=(m[:, None] < 6) & (n[None, :] < 25) & (col[None, :] < 6288))


def kda_input_projection(x, weight, *, out):
    """Project the six local rows into a caller-owned contiguous BF16 buffer."""
    for t, shape in ((x, (6, 7168)), (weight, (6288, 7168)), (out, (6, 6288))):
        if (not t.is_cuda or t.shape != shape or t.dtype != torch.bfloat16 or t.device != x.device
                or not t.is_contiguous() or t.data_ptr() % 16):
            raise ValueError(f"Expected a contiguous, 16-byte aligned BF16 GPU tensor of shape {shape}")
    start = out.data_ptr()
    end = start + out.numel() * out.element_size()
    for t in (x, weight):
        if t.data_ptr() < end and start < t.data_ptr() + t.numel() * t.element_size():
            raise ValueError("out must not overlap x or weight")
    if not torch.version.hip or not torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx950"):
        raise ValueError("Expected a gfx950 GPU")
    with torch.cuda.device(x.device):
        _tlx_kda_input_projection[(252, )](x, weight, out, num_warps=4, num_stages=1)
    return out
