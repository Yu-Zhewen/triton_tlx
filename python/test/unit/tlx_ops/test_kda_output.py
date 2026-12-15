"""Per-head RMSNorm, sigmoid gating and BF16 projection in eager and graph modes."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna4

from triton.tlx.ops import InvalidInput, kda_output

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="requires gfx950")


@pytest.mark.parametrize("stride", [6144, 6288])
@pytest.mark.parametrize("gain_dtype", [torch.bfloat16, torch.float32])
def test_kda_output(stride, gain_dtype):
    torch.manual_seed(31)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((6, 1536), **opts)
    packed = torch.randn((6, stride), **opts)
    gate = packed[:, 4608:6144]
    gain = torch.randn((128, ), dtype=gain_dtype, device="cuda").mul_(.2).add_(1.)
    weight = torch.randn((7168, 1536), **opts).mul_(1536**-0.5)
    out = torch.empty((6, 7168), **opts)

    def run():
        return kda_output(x, gate, gain, weight, out=out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run() is out
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)

    for case in range(2):
        x.normal_()
        packed.normal_()
        if case:
            x[0].zero_()
            x[2].mul_(1e-4)
            x[3].mul_(128.)
            gate.mul_(8.)
            weight.neg_()
            gain.neg_()
        values = x.float().view(6, 12, 128)
        norm = values * (values.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * gain.float()
        gated = (norm.view(6, 1536) * gate.float().sigmoid()).bfloat16()
        expected = (gated.float() @ weight.float().T).bfloat16()
        inputs = (x, packed, gain, weight)
        snapshots = [t.clone() for t in inputs]
        for call in (run, graph.replay):
            out.fill_(float("nan"))
            call()
            torch.testing.assert_close(out, expected, rtol=.015625, atol=.015625)
            assert (out.float() - expected.float()).norm() <= .005 * expected.float().norm()
            for t, saved in zip(inputs, snapshots):
                assert torch.equal(t, saved)


def test_kda_output_rejects_invalid_inputs():
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.empty((6, 1536), **opts)
    packed = x.new_empty((6, 6288))
    gate = packed[:, 4608:6144]
    args = dict(x=x, gate=gate, gain=x.new_empty((128, )), weight=x.new_empty((7168, 1536)), out=x.new_empty((6, 7168)))
    for bad in (
        dict(out=args["weight"].flatten()[:6 * 7168].view(6, 7168)),
        dict(x=x[:5]),
        dict(x=gate),
        dict(gate=packed[:, 1:1537]),
        dict(gate=packed[:, :3072:2]),
        dict(gate=gate.float()),
        dict(gain=x.new_empty((127, ))),
        dict(weight=args["weight"].T.contiguous().T),
        dict(out=args["out"][:, :4096]),
    ):
        with pytest.raises(InvalidInput):
            kda_output(**(args | bad))
