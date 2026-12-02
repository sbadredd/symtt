"""Recompressed Hadamard products agree with the exact product when the rank cap is loose."""

import pytest
import torch

from symtt import SymTT, broadcast_factors, tt_svd
from symtt.ops import hatt, hatt_iterative, hround, rsi, tci

RMAX = 64
EPS = 1e-10


def _rel_error(result: torch.Tensor, ref: torch.Tensor) -> float:
    return (torch.norm(result - ref) / torch.norm(ref)).item()


def _pair(seed: int, shape=(4, 5, 3, 4)):
    torch.manual_seed(seed)
    a, _ = tt_svd(torch.rand(*shape, dtype=torch.float64))
    b, _ = tt_svd(torch.rand(*shape, dtype=torch.float64))
    return a, b


OPS = {
    "hround": lambda a, b: hround(a, b, rmax=RMAX, eps=EPS),
    "hatt": lambda a, b: hatt(a, b, rmax=RMAX, eps=EPS),
    "hatt_iterative": lambda a, b: hatt_iterative(a, b, nswp=2, rmax=RMAX, eps=EPS),
    "tci": lambda a, b: tci([a, b], rmax=RMAX, eps=EPS, verbose=False),
    "rsi": lambda a, b: rsi([a, b], rmax=RMAX, eps=EPS, verbose=False),
}


@pytest.mark.parametrize("name", list(OPS))
def test_op_matches_exact_hadamard(name):
    a, b = _pair(0)
    ref = a.full() * b.full()
    res = OPS[name](a, b)
    assert res.full().shape == ref.shape
    assert _rel_error(res.full(), ref) < 1e-6


@pytest.mark.parametrize("name", list(OPS))
def test_op_on_broadcast_symbolic_factors(name):
    """x,y * y,z broadcast to x,y,z and multiplied with every recompression strategy."""
    torch.manual_seed(1)
    ta, tb = torch.rand(4, 5, dtype=torch.float64), torch.rand(5, 3, dtype=torch.float64)
    sa = SymTT(tt_svd(ta)[0], ["x", "y"])
    sb = SymTT(tt_svd(tb)[0], ["y", "z"])
    a_bc, b_bc = broadcast_factors([sa, sb], name_order=["x", "y", "z"])
    assert a_bc.names == b_bc.names == ["x", "y", "z"]
    ref = ta[:, :, None] * tb[None, :, :]
    res = OPS[name](a_bc.tt, b_bc.tt)
    assert _rel_error(res.full(), ref) < 1e-6


MULTIPLY_METHODS = ["exact", "round", "hround", "hatt", "hatt_iterative", "tci", "rsi"]


@pytest.mark.parametrize("method", MULTIPLY_METHODS)
def test_multiply_broadcasts_and_matches_exact(method):
    from symtt import SymTensor
    from symtt.ops import multiply

    torch.manual_seed(0)
    f = torch.rand(3, 4, dtype=torch.float64)  # x, y
    g = torch.rand(4, 5, dtype=torch.float64)  # y, z
    h = torch.rand(3, 5, dtype=torch.float64)  # x, z
    factors = [
        SymTensor(f, ["x", "y"]).tt_svd(),
        SymTensor(g, ["y", "z"]),  # dense input is TT-SVD'd
        SymTensor(h, ["x", "z"]).tt_svd(),
    ]
    res = multiply(factors, method=method, rmax=RMAX, eps=EPS)
    assert isinstance(res, SymTT)
    assert res.names == ["x", "y", "z"]
    ref = torch.einsum("xy,yz,xz->xyz", f, g, h)
    assert _rel_error(res.full().tensor, ref) < 1e-6
