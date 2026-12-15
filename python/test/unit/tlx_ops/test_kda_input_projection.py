"""Kimi K3.1 KDA input projection, eager and graph replay."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna4

from triton.tlx.ops import InvalidInput, kda_input_projection

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="requires gfx950")


def test_projection():
    torch.manual_seed(31)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((6, 7168), **opts)
    weight = torch.randn((6288, 7168), **opts).mul_(7168**-0.5)
    storage = x.new_full((6 * 6288 + 128, ), 37)
    out = storage[64:-64].view(6, 6288)

    def run():
        return kda_input_projection(x, weight, out=out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run() is out
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)

    for case in ("normal", "stress", "one_hot"):
        x.normal_()
        if case == "stress":
            weight.neg_()
            x[0].zero_()
            x[2].mul_(1e-4)
            x[3].mul_(128)
        if case == "one_hot":
            # Probe K boundaries and the final output column. No numeric
            # tolerance is needed for a single BF16 product per dot.
            idx = torch.tensor([0, 127, 128, 1023, 6144, 7167], device="cuda")
            x.zero_()
            x[torch.arange(6, device="cuda"), idx] = 1
            weight[-1, idx] = torch.arange(1, 7, **opts)
            expected = weight[:, idx].T
        else:
            expected = (x.float() @ weight.float().T).bfloat16()
        x0, w0 = x.clone(), weight.clone()
        for call in (run, graph.replay):
            out.fill_(float("nan"))
            call()
            if case == "one_hot":
                assert torch.equal(out, expected)
            else:
                diff = (out.float() - expected.float()).abs()
                rms = expected.float().square().mean(dim=1, keepdim=True).sqrt()
                assert torch.all(diff <= 0.015625 * expected.float().abs() + 0.001 * rms)
                assert torch.all(diff.norm(dim=1) <= 0.005 * expected.float().norm(dim=1))
            assert torch.equal(x, x0)
            assert torch.equal(weight, w0)
            assert torch.all(storage[:64] == 37) and torch.all(storage[-64:] == 37)


def test_invalid_projection():
    x = torch.empty((6, 7168), device="cuda", dtype=torch.bfloat16)
    w = x.new_empty((6288, 7168))
    y = x.new_empty((6, 6288))
    args = dict(x=x, weight=w, out=y)
    for bad in (
        dict(x=x[:5]),
        dict(x=x.float()),
        dict(x=x.new_empty((x.numel() + 1, ))[1:].view_as(x)),
        dict(x=x.new_empty((6, 7168 + 8))[:, :7168]),
        dict(weight=w[:-1]),
        dict(weight=w.T.contiguous().T),
        dict(out=y[:, :-1]),
        dict(out=y.float()),
        dict(out=y.new_empty((y.numel() + 1, ))[1:].view_as(y)),
        dict(out=x.flatten()[:y.numel()].view_as(y)),
        dict(out=w.flatten()[8:8 + y.numel()].view_as(y)),
    ):
        with pytest.raises(InvalidInput):
            kda_input_projection(**(args | bad))
