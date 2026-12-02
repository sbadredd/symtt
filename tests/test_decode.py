"""symtt.decode.topk: beam-search top-k assignments of a SymTT."""

import math

import torch

from symtt import SymTT, tt_svd
from symtt.decode import topk


def _make_symtt(tensor: torch.Tensor, names: list[str]) -> SymTT:
    tt, _ = tt_svd(tensor.float(), eps=1e-10)
    return SymTT(tt, names)


def test_finds_global_maximum():
    torch.manual_seed(0)
    tensor = torch.randn(3, 4, 5)
    _, values = topk(_make_symtt(tensor, ["a", "b", "c"]), k=1, open_sites=5)
    assert math.isclose(values[0], tensor.max().item(), rel_tol=1e-4)


def test_values_sorted():
    torch.manual_seed(1)
    _, values = topk(_make_symtt(torch.randn(4, 5, 3), ["x", "y", "z"]), k=5, open_sites=2)
    assert all(values[i] >= values[i + 1] for i in range(len(values) - 1))


def test_assignments_match_values():
    torch.manual_seed(2)
    tensor = torch.randn(3, 4, 5)
    names = ["a", "b", "c"]
    assignments, values = topk(_make_symtt(tensor, names), k=3, open_sites=2)
    for assign, val in zip(assignments, values):
        assert set(assign) == set(names)
        assert math.isclose(tensor[assign["a"], assign["b"], assign["c"]].item(), val, rel_tol=1e-3)


def test_matches_brute_force_when_exact():
    torch.manual_seed(3)
    tensor = torch.randn(2, 3, 2)
    k = 5
    _, values = topk(_make_symtt(tensor, ["a", "b", "c"]), k=k, open_sites=3)
    expected = torch.topk(tensor.flatten(), k).values.tolist()
    for v, e in zip(values, expected):
        assert math.isclose(v, e, rel_tol=1e-3)


def test_nonnegative_heuristic_finds_max():
    """Rank-1 nonnegative tensor: marginals rank perfectly, even with open_sites=1."""
    torch.manual_seed(4)
    vecs = [torch.rand(d) for d in (3, 4, 5, 2)]
    tensor = torch.einsum("a,b,c,d->abcd", *vecs)
    _, values = topk(_make_symtt(tensor, ["a", "b", "c", "d"]), k=1, open_sites=1)
    assert math.isclose(values[0], tensor.max().item(), rel_tol=1e-4)
