"""Causal MLA verification with mutable prefix lengths and graph replay."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna4
from triton.tlx.ops import InvalidInput, mla_window_verify

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="requires gfx950")


def _reference(q, k, v, cache, indices, lengths, scale):
    results = []
    offset = 0
    for i, length in enumerate(lengths):
        prefix = cache.float()[indices[offset:offset + length].long(), 0]
        offset += length
        rows = slice(6 * i, 6 * (i + 1))
        keys = torch.cat((prefix, k[rows, 0].float()))
        values = torch.cat((prefix[:, :512], v[rows, 0].float()))
        age = length + torch.arange(6, device=q.device)[:, None] - torch.arange(length + 6, device=q.device)
        logits = (q[rows].float() @ keys.T) * scale
        logits.masked_fill_(((age < 0) | (age > 1023))[:, None], -torch.inf)
        results.append(logits.softmax(-1) @ values)
    return torch.cat(results).to(q.dtype)


@pytest.mark.parametrize("batch", [1, 4, 12])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_mla_window_verify(batch, index_dtype):
    torch.manual_seed(42)
    rows = batch * 6
    slots = 1100 * batch
    scale = 192**-0.5
    opts = dict(dtype=torch.bfloat16, device="cuda")
    q = torch.randn(rows, 12, 576, **opts)
    k = torch.randn(rows, 1, 576, **opts)
    v = torch.randn(rows, 1, 512, **opts)
    cache = torch.randn(slots, 1, 576, device="cuda").to(torch.float8_e4m3fn)
    indices = torch.randperm(slots, device="cuda", dtype=index_dtype)
    ptr = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
    out = torch.empty(rows, 12, 512, **opts)

    def run():
        return mla_window_verify(q, k, v, cache, ptr, indices, scale=scale, out=out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    torch.cuda.current_stream().wait_stream(stream)

    for lengths in ([1023] * batch, [0] * batch, [1, 31, 32, 127, 128, 129, 1024, 1100] * 2, [1100] * batch):
        lengths = lengths[:batch]
        ptr[1:].copy_(torch.tensor(lengths, device="cuda").cumsum(0))
        q.normal_()
        k.normal_()
        v.normal_()
        indices.copy_(torch.randperm(slots, device="cuda", dtype=index_dtype))
        expected = _reference(q, k, v, cache, indices, lengths, scale)
        snapshot = [t.clone() for t in (q, k, v, cache, ptr, indices)]
        for replay in (run, graph.replay):
            out.fill_(torch.nan)
            replay()
            torch.testing.assert_close(out, expected, atol=0.04, rtol=0.02)
            for original, saved in zip((q, k, v, cache, ptr, indices), snapshot):
                assert torch.equal(original.view(torch.uint8), saved.view(torch.uint8))

    with pytest.raises(InvalidInput):
        mla_window_verify(q, k, v, cache, ptr, indices.float(), scale=scale, out=out)
