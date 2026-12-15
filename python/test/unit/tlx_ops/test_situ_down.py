"""Six-token SiTU, shared-expert projection and exact routed BF16 cast."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna4

from triton.tlx.ops import InvalidInput, situ_down

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="requires gfx950")


def _inputs():
    front = torch.randn((6, 6016), device="cuda", dtype=torch.float32)
    weight = torch.randn((7168, 768), device="cuda", dtype=torch.bfloat16).mul_(768**-0.5)
    # The caller places the output after the separate routed latent.
    storage = weight.new_full((6 * (3584 + 7168) + 128, ), 37)
    out = storage[6 * 3584:-128].view(6, 7168)
    return front, weight, storage, out


def _oracle(gate_up, weight):
    g, u = gate_up.chunk(2, dim=1)
    h = (4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(u / 25))
    return (h.bfloat16().float() @ weight.float().T).bfloat16()


@pytest.mark.parametrize("cast", [False, True])
def test_situ_down_eager_and_graph(cast):
    torch.manual_seed(31)
    front, weight, storage, out = _inputs()
    gate_up = front[:, :1536]
    routed = front[:, 1536 + 896:]
    guarded = weight.new_full((6 * 3584 + 256, ), 53)
    cast_out = guarded[128:-128].view(6, 3584)
    extra = dict(routed_input=routed, routed_out=cast_out) if cast else {}

    def run():
        return situ_down(gate_up, weight, out=out, **extra)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run() is out
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)

    for stress in (False, True):
        front.normal_()
        if stress:
            weight.neg_()
            gate_up[0, :768].zero_()
            gate_up[1].mul_(1e-3)
            gate_up[2].mul_(64)
            gate_up[3, 768:].zero_()
            gate_up[4, :768].mul_(4)
            # Signed zeros and halfway cases check rounding to nearest even.
            routed[:, :6] = front.new_tensor([0., -0., 1 + 2**-8, 1 + 3 * 2**-8, -1 - 2**-8, -1 - 3 * 2**-8])
            routed[:, -1] = torch.arange(6, device="cuda").float() + 11.
        initial_front, initial_weight = front.clone(), weight.clone()
        ref = _oracle(gate_up, weight).float()
        expected_cast = routed.bfloat16().view(torch.int16)
        for call in (run, graph.replay):
            out.fill_(float("nan"))
            if cast:
                cast_out.fill_(float("nan"))
            call()
            diff = (out.float() - ref).abs()
            # Saturated and tiny rows need different absolute tolerances.
            rms = ref.square().mean(dim=1, keepdim=True).sqrt()
            assert torch.all(diff <= 0.015625 * ref.abs() + 0.006 * rms)
            assert torch.all(diff.norm(dim=1) <= 0.002 * ref.norm(dim=1))
            assert torch.equal(front, initial_front)
            assert torch.equal(weight, initial_weight)
            assert torch.all(storage[:6 * 3584] == 37)
            assert torch.all(storage[-128:] == 37)
            if cast:
                assert torch.equal(cast_out.view(torch.int16), expected_cast)
                assert torch.all(guarded[:128] == 53)
                assert torch.all(guarded[-128:] == 53)


def test_situ_down_rounds_before_projection():
    front, weight, _, out = _inputs()
    gate_up = front[:, :1536].fill_(1.0)
    gate_up[:, -1] = 1.001
    weight.zero_()
    weight[:, 0] = 1
    weight[1::2, -1] = -1
    # The first and last channels differ in FP32. Both round to 0.71484375
    # in BF16, so subtracting them across waves must give exactly zero.
    situ_down(gate_up, weight, out=out)
    assert torch.all(out[:, ::2] == 0.71484375)
    assert torch.all(out[:, 1::2] == 0)


def test_situ_down_rejects_invalid_inputs():
    front, weight, _, out = _inputs()
    args = dict(gate_up=front[:, :1536], weight=weight, out=out)
    for bad in (
        dict(gate_up=front[:5, :1536]),
        dict(gate_up=front[:, :1536].contiguous()),
        dict(gate_up=front[:, 1:1537]),
        dict(gate_up=front[:, :3072:2]),
        dict(gate_up=front.bfloat16()[:, :1536]),
        dict(weight=weight[:, :-1]),
        dict(weight=weight.T.contiguous().T),
        dict(weight=weight.float()),
        dict(out=out[:, :-1]),
        dict(out=out.float()),
        dict(out=weight.flatten()[:out.numel()].view_as(out)),
        dict(out=front.view(torch.bfloat16).flatten()[:out.numel()].view_as(out)),
    ):
        with pytest.raises(InvalidInput):
            situ_down(**(args | bad))
    args.update(routed_input=front[:, 2432:], routed_out=weight.new_empty((6, 3584)))
    for bad in (
        dict(routed_input=None),
        dict(routed_out=None),
        dict(routed_input=front[:, 2431:-1]),
        dict(routed_input=front[:, 2432:].contiguous()),
        dict(routed_input=front.bfloat16()[:, 2432:]),
        dict(routed_out=args["routed_out"].float()),
        dict(routed_out=args["routed_out"][:-1]),
        dict(routed_out=out[:, ::2]),
        dict(routed_out=out.view(-1)[:6 * 3584].view(6, 3584)),
        dict(routed_out=weight[:28].view(6, 3584)),
        dict(routed_out=front.view(torch.bfloat16).flatten()[:6 * 3584].view(6, 3584)),
    ):
        with pytest.raises(InvalidInput):
            situ_down(**(args | bad))
