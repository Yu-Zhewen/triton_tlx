"""Six-row BF16 RMSNorm and projection on gfx950, eager and graph replay."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna4
from triton.tlx.ops import InvalidInput, rmsnorm_gemv

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="requires gfx950")


def _norm(x, gain):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1e-5) * gain.float()).bfloat16()


def _inputs(stride):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    latent = torch.randn((6, stride), **opts)
    q_gain = torch.randn((1536, ), **opts).mul_(0.2).add_(1.)
    kv_gain = torch.randn((512, ), **opts).mul_(0.2).add_(1.)
    weight = torch.randn((6400, 1536), **opts).mul_(1536**-0.5)
    return latent, q_gain, kv_gain, weight


@pytest.mark.parametrize("stride,inplace", [(2112, False), (2112, True), (3808, True)])
def test_rmsnorm_gemv(stride, inplace):
    torch.manual_seed(31)
    latent, q_gain, kv_gain, weight = _inputs(stride)
    q, kv = latent[:, :1536], latent[:, 1536:2048]
    q_norm = latent.new_empty((6, 1536))
    kv_norm = kv if inplace else latent.new_empty((6, 512))
    out = latent.new_empty((6, 6400))

    def run():
        return rmsnorm_gemv(q, kv, q_gain, kv_gain, weight, q_norm=q_norm, kv_norm=kv_norm, out=out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run() is out
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)

    for case in range(2):
        latent.normal_()
        if case:
            latent[0].zero_()
            q[2].mul_(1e-4)
            kv[3].mul_(128.)
            weight.neg_()
        original = latent.clone()
        ref_q, ref_kv = _norm(q, q_gain), _norm(kv, kv_gain)
        ref_out = (ref_q.float() @ weight.float().T).bfloat16()
        for call in (run, graph.replay):
            latent.copy_(original)
            q_norm.fill_(float("nan"))
            out.fill_(float("nan"))
            if not inplace:
                kv_norm.fill_(float("nan"))
            call()
            for actual, ref in ((q_norm, ref_q), (kv_norm, ref_kv), (out, ref_out)):
                torch.testing.assert_close(actual, ref, atol=0.015625, rtol=0.015625)
                diff = actual.float() - ref.float()
                assert diff.norm() <= 0.005 * ref.float().norm()
            assert torch.equal(q, original[:, :1536])
            assert torch.equal(latent[:, 2048:], original[:, 2048:])
            if not inplace:
                assert torch.equal(kv, original[:, 1536:2048])


def test_rmsnorm_gemv_rejects_invalid_inputs():
    latent, q_gain, kv_gain, weight = _inputs(2112)
    q, kv = latent[:, :1536], latent[:, 1536:2048]
    args = dict(q=q, kv=kv, q_gain=q_gain, kv_gain=kv_gain, weight=weight, q_norm=latent.new_empty((6, 1536)),
                kv_norm=latent.new_empty((6, 512)), out=latent.new_empty((6, 6400)))
    for bad in (
        dict(q=q[:5]),
        dict(q=latent[:, 1:1537]),
        dict(kv=latent[:, :1024:2]),
        dict(q_gain=q_gain[:-1]),
        dict(kv_gain=kv_gain.float()),
        dict(weight=weight[:2304]),
        dict(weight=weight.T.contiguous().T),
        dict(q_norm=latent[:, :1536]),
        dict(kv_norm=latent[:, :512]),
        dict(out=args["out"][:, :-1]),
    ):
        with pytest.raises(InvalidInput):
            rmsnorm_gemv(**(args | bad))
