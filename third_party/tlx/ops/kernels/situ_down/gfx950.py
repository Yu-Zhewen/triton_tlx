"""Six-row SiTU and shared-expert projection with an optional routed cast on gfx950."""

import torch
import triton
import triton.language as tl
from triton.language.extra import tlx

# K-contiguous 16-byte loads for [wave, row, K] and [wave, K, column].
_ACT = tlx.layout(shape=((16, 4, 4), (4, 2)), stride=((4, 64, 512), (1, 256)))
_WEIGHT = tlx.layout(shape=((8, 8, 4), (8, 4)), stride=((256, 1, 2048), (32, 8)))


@triton.jit
def _situ(g, u):
    # Reuse exp(-abs(g)/2) for tanh(g/4) and sigmoid(g). Both exponentials
    # have nonpositive arguments, including for saturated negative inputs.
    e = tl.exp2(tl.abs(g) * -0.7213475204444817)
    f = tl.exp2(tl.abs(u) * -0.11541560327111708)
    e2 = e * e
    gate = ((1.0 - e) * tl.where(g < 0.0, e2, 1.0)) / ((1.0 + e) * (1.0 + e2))
    up = (1.0 - f) / (1.0 + f)
    # Avoid cancellation in 1-exp near zero with the leading Taylor terms.
    gate = tl.where(tl.abs(g) < 0.004, tl.abs(g) * (0.125 + g * 0.0625), gate)
    up = tl.where(tl.abs(u) < 0.0125, tl.abs(u) * 0.04, up)
    signed_gate = tl.where((g < 0.0) != (u < 0.0), -gate, gate)
    return (100.0 * signed_gate * up).to(tl.bfloat16)


@triton.jit
def _tlx_situ_down(X, W, Y, RoutedInput, RoutedOut, CAST: tl.constexpr):
    tile = tl.program_id(0)
    # 224 projection tiles leave space on a 256-CU GPU. Four additional
    # programs per token cast disjoint segments of the routed projection.
    # This branch has no dependency on the SiTU or matrix product.
    if CAST:
        if tile >= 224:
            part = tile - 224
            token = part // 4
            d = (part % 4) * 1024 + tl.arange(0, 1024)
            x = tl.load(RoutedInput + token * 6016 + d, mask=d < 3584, other=0.)
            tl.store(RoutedOut + token * 3584 + d, x.to(tl.bfloat16), mask=d < 3584)
            return

    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 32], True, [4, 1, 1])
    lhs: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    xl: tl.constexpr = _ACT
    wl: tl.constexpr = _WEIGHT
    wave = tl.reshape(tl.arange(0, 4), (4, 1, 1))
    # Six live rows. Duplicate the last row to keep spare lanes in bounds.
    m = tl.reshape(tl.minimum(tl.arange(0, 8), 5), (1, 8, 1))
    k = tl.arange(0, 64)
    cols = tl.arange(0, 32)
    xoff = tlx.require_layout(m * 6016 + wave * 64 + tl.reshape(k, (1, 1, 64)), xl)
    woff = tlx.require_layout(tl.reshape(cols, (1, 1, 32)) * 768 + wave * 64 + tl.reshape(k, (1, 64, 1)), wl)

    # Issue the weight stream first. Each wave covers 64 K channels in
    # each of three 256-channel bands, with no split across programs.
    weights = ()
    for i in tl.static_range(3):
        base = W + tile * (32 * 768) + i * 256
        weights += (tlx.buffer_load(base, woff, cache=".cg", contiguity=8), )
    tlx.amd_sched_barrier()
    gates = ()
    ups = ()
    for i in tl.static_range(3):
        gates += (tlx.buffer_load(X + i * 256, xoff, contiguity=4), )
        ups += (tlx.buffer_load(X + 768 + i * 256, xoff, contiguity=4), )
    tlx.amd_sched_barrier()

    # Add eight BF16 elements of padding after every two 64-channel rows.
    pad: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[128, 8]], [16, 16, 64], order=[2, 1, 0])
    buf = tlx.local_view(tlx.local_alloc((16, 16, 64), tl.bfloat16, 1, layout=pad), 0)
    for i in tl.static_range(3):
        act = _situ(gates[i], ups[i])
        tlx.local_store(tlx.local_slice(buf, [4 * i, 0, 0], [4, 8, 64]), act)
    tl.debug_barrier()

    acc = tlx.zeros((4, 16, 32), tl.float32, layout=mma)
    for i in tl.static_range(3):
        # MFMA rows 8..15 never contribute to a stored output.
        a = tlx.local_load(tlx.local_slice(buf, [4 * i, 0, 0], [4, 16, 64]), layout=lhs)
        b = tlx.require_layout(weights[i], rhs, pin=False)
        acc = tl.dot(a, b, acc=acc, allow_tf32=False, out_dtype=tl.float32)
    y = tl.sum(tlx.release_layout(acc), axis=0)
    row = tl.arange(0, 16)
    tl.store(Y + row[:, None] * 7168 + tile * 32 + cols[None, :], y.to(tl.bfloat16), mask=row[:, None] < 6)


def situ_down(gate_up, weight, *, out, routed_input=None, routed_out=None):
    """Compute the Kimi K3.1 TP8 shared expert's local output on gfx950.

    Split gate_up into two equal column slices g and u. Compute
    h = BF16(4 * tanh(g / 4) * sigmoid(g) * 25 * tanh(u / 25)), then
    out = BF16(h @ weight.T). Activation math and dot accumulation use
    FP32. The activation uses exponential identities and a near-zero
    approximation, so rounding can differ from separate library calls.

    gate_up is FP32 [6, 1536] with element strides (6016, 1), the slice
    of the merged projection containing the gate and up channels.
    weight is BF16 [7168, 768] with strides (768, 1). Pass a separate
    BF16 output [6, 7168] with strides (7168, 1).

    Optionally supply both routed_input and routed_out to cast a second
    FP32 [6, 3584] slice with strides (6016, 1) to a contiguous BF16
    [6, 3584] tensor in the same launch. Neither output may overlap an
    input or the other output. All start addresses must be 16-byte
    aligned and on the same GPU. Forward only. Returns out and leaves
    the inputs unchanged.
    """
    cast = routed_input is not None
    if cast != (routed_out is not None):
        raise ValueError("routed_input and routed_out must be supplied together")
    inputs = (gate_up, weight)
    outputs = (out, )
    specs = (
        ("gate_up", gate_up, torch.float32, (6, 1536), (6016, 1)),
        ("weight", weight, torch.bfloat16, (7168, 768), (768, 1)),
        ("out", out, torch.bfloat16, (6, 7168), (7168, 1)),
    )
    if cast:
        inputs += (routed_input, )
        outputs += (routed_out, )
        specs += (
            ("routed_input", routed_input, torch.float32, (6, 3584), (6016, 1)),
            ("routed_out", routed_out, torch.bfloat16, (6, 3584), (3584, 1)),
        )
    for name, tensor, dtype, shape, strides in specs:
        if (not tensor.is_cuda or tensor.device != gate_up.device or tensor.dtype != dtype or tensor.shape != shape
                or tensor.stride() != strides or tensor.data_ptr() % 16):
            raise ValueError(f"{name} must be a 16-byte aligned {dtype} GPU tensor of shape {shape} and strides {strides}")
    for i, dst in enumerate(outputs):
        start = dst.data_ptr()
        end = start + dst.numel() * dst.element_size()
        for tensor in inputs + outputs[:i]:
            span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor.shape[1]
            if tensor.data_ptr() < end and start < tensor.data_ptr() + span * tensor.element_size():
                raise ValueError("output buffers must not overlap each other or the inputs")
    with torch.cuda.device(gate_up.device):
        grid = (248 if cast else 224, )
        _tlx_situ_down[grid](gate_up, weight, out, routed_input, routed_out, cast, num_warps=4, num_stages=1)
    return out
