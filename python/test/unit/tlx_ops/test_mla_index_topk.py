"""Exact six-row MLA selection under changing lengths and graph replay."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna4
from triton.tlx.ops import InvalidInput, mla_index_topk

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="requires gfx950")


def _reference(scores, lengths, pages):
    # Independent stable CPU sort on the unsigned FP32 order. Exact ties
    # retain the lowest column indices, then map through the page table.
    scores, pages = scores.cpu(), pages.cpu()[0]
    expected = torch.full((6, 2048), -1, dtype=torch.int32)
    for row, n in enumerate(lengths):
        if not 0 < n <= scores.shape[1]:
            continue
        if n <= 2048:
            expected[row, :n] = pages[:n]
        else:
            raw = scores[row, :n].view(torch.int32).long()
            ordered = torch.where(raw < 0, ~raw, raw | (1 << 31))
            cols = torch.argsort(ordered, descending=True, stable=True)[:2048]
            expected[row] = pages[cols].sort().values
    return expected


@pytest.mark.parametrize("width,stride", [(17, 17), (4224, 131072), (8192, 8192)])
def test_mla_index_topk(width, stride):
    torch.manual_seed(42)
    scores = torch.empty((6, stride), device="cuda")[:, :width]
    scores.normal_()
    opts = dict(device="cuda", dtype=torch.int32)
    lengths = torch.full((6, ), width, **opts)
    pages = torch.randperm(width + 19, **opts).reshape(1, -1)
    out = torch.empty((6, 2048), **opts)

    def run():
        return mla_index_topk(scores, lengths, pages, out=out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    torch.cuda.current_stream().wait_stream(stream)

    for case, ends in enumerate((
        [width - 5 + r for r in range(6)],
        [min(width, n) for n in (0, 1, 2047, 2048, 2049, 4097)],
        [width] * 6,
        [-1, width + 1, 2, width, width - 1, 0],
    )):
        lengths.copy_(torch.tensor(ends, **opts))
        pages[0].copy_(torch.randperm(pages.shape[1], **opts) + 10007)
        scores.normal_()
        if case == 2:
            scores[0].fill_(1.)
            scores[1].mul_(1e-6).add_(4.25)
            scores[2].mul_(1e-16)
            scores[3, ::2] = -0.
            scores[3, 1::2] = 0.
            scores[4].fill_(-float("inf"))
            scores[4, ::13] = float("inf")
            scores[5].abs_().neg_().round_()
        expected = _reference(scores, ends, pages)
        snapshot = [t.clone() for t in (scores, lengths, pages)]
        for replay in (run, graph.replay):
            out.fill_(-2)
            replay()
            actual = out.cpu()
            for row, n in enumerate(ends):
                if 2048 < n <= width:
                    actual[row] = actual[row].sort().values
            assert torch.equal(actual, expected)
            for src, saved in zip((scores, lengths, pages), snapshot):
                assert torch.equal(src.view(torch.uint8), saved.view(torch.uint8))


@pytest.mark.parametrize("width", [2145, 8192])
def test_mla_index_topk_boundary_buckets(width):
    # The sample runs at 64:128 and 128:192 are +1 and -1. This centers
    # the bucket [0, 0.025) at index 32, with exactly 2016 higher scores.
    scores = torch.full((6, width), -1., device="cuda")
    scores[:, :2080] = 1.
    scores[:, 128:192] = -1.
    scores[0, 2080:2144] = 0.01  # Exactly 64 candidates, 32 retained.
    scores[1, 2080:2145] = 0.01  # A constant overflow bucket.
    scores[2, 2080:2145] = torch.linspace(0.001, 0.024, 65, device="cuda")
    scores[3, 2080:2144] = torch.linspace(0.024, 0.001, 64, device="cuda")
    scores[4, 2080:2145] = -0.
    scores[4, 2081:2145:2] = 0.
    scores[5, 2080:2145] = -float("inf")
    scores[5, 64:192] = float("inf")
    scores[:, 2145:] = float("inf")  # Inactive scores must never win.
    opts = dict(device="cuda", dtype=torch.int32)
    pages = (torch.randperm(width, **opts) + 1000007).reshape(1, -1)
    lengths = torch.full((6, ), 2145, **opts)
    expected = _reference(scores, [2145] * 6, pages)
    storage = torch.full((6 * 2048 + 32, ), -42, **opts)
    out = storage[16:-16].reshape(6, 2048)
    for _ in range(3):
        out.fill_(-2)
        mla_index_topk(scores, lengths, pages, out=out)
        assert torch.equal(out.cpu().sort(dim=1).values, expected)
        assert (storage[:16] == -42).all() and (storage[-16:] == -42).all()


def test_mla_index_topk_rejects_invalid_inputs():
    scores = torch.empty((6, 8193), device="cuda")
    opts = dict(device="cuda", dtype=torch.int32)
    lengths = torch.zeros((6, ), **opts)
    pages = torch.empty((1, 8193), **opts)
    out = torch.empty((6, 2048), **opts)
    x = scores[:, :8192]
    for s, l, p, o in (
        (scores, lengths, pages, out),
        (x[:5], lengths, pages, out),
        (x[:, ::2], lengths, pages, out),
        (x.half(), lengths, pages, out),
        (x, lengths.long(), pages, out),
        (x, lengths, pages[:, :8191], out),
        (x, lengths, pages, out[:, :2047]),
    ):
        with pytest.raises(InvalidInput):
            mla_index_topk(s, l, p, out=o)
