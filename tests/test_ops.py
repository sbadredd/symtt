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
    # tt_svd decomposes in float32 by default, so the factors carry float32 rounding.
    assert _rel_error(res.full().tensor, ref) < 1e-5


# ---------------------------------------------------------------- truncating regime

TRUNC_OPS = {
    "hround": lambda a, b, r: hround(a, b, rmax=r, eps=0.0),
    "hatt": lambda a, b, r: hatt(a, b, rmax=r, eps=0.0),
    "hatt_iterative": lambda a, b, r: hatt_iterative(a, b, rmax=r, eps=0.0, nswp=2),
    "tci": lambda a, b, r: tci([a, b], rmax=r, eps=0.0, verbose=False),
    "rsi": lambda a, b, r: rsi([a, b], rmax=r, eps=0.0, verbose=False),
}


@pytest.mark.parametrize("name", list(TRUNC_OPS))
def test_ops_truncate_to_rmax_with_bounded_error(name):
    """With rmax below the product's rank: ranks are capped and the error stays within a
    constant factor of the best rank-rmax TT-SVD of the exact product (none of these methods
    is optimal; the factor guards against regressions)."""
    from helpers import rand_tt

    for seed in range(4):
        torch.manual_seed(seed)
        a, b = rand_tt([4] * 7, 5, positive=True), rand_tt([4] * 7, 5, positive=True)
        ref = a.full() * b.full()
        prev = float("inf")
        for rmax in (3, 6, 12):
            out = TRUNC_OPS[name](a, b, rmax)
            assert max(out.ranks) <= rmax
            err = _rel_error(out.full(), ref)
            best = _rel_error((a * b).round(eps=0.0, rmax=rmax)[0].full(), ref)
            assert err <= 20 * best + 1e-10, (seed, rmax, err, best)
            assert err <= prev * 1.5  # more rank does not make things (much) worse
            prev = err


@pytest.mark.parametrize("name", list(TRUNC_OPS))
def test_ops_eps_controls_rank(name):
    """A loose eps gives smaller ranks than a tight one, with an error to match."""
    from helpers import rand_tt

    a, b = rand_tt([4] * 6, 4, positive=True), rand_tt([4] * 6, 4, positive=True)
    ref = a.full() * b.full()
    ops = {
        "hround": lambda e: hround(a, b, rmax=64, eps=e),
        "hatt": lambda e: hatt(a, b, rmax=64, eps=e),
        "hatt_iterative": lambda e: hatt_iterative(a, b, rmax=64, eps=e, nswp=2),
        "tci": lambda e: tci([a, b], rmax=64, eps=e, verbose=False),
        "rsi": lambda e: rsi([a, b], rmax=64, eps=e, verbose=False),
    }
    tight, loose = ops[name](1e-12), ops[name](1e-2)
    assert max(loose.ranks) < max(tight.ranks)
    assert _rel_error(tight.full(), ref) < 1e-8
    assert _rel_error(loose.full(), ref) < 0.1


# ---------------------------------------------------------------- options


OPTION_VARIANTS = {
    "hround_no_scale": lambda a, b: hround(a, b, rmax=RMAX, eps=EPS, extract_scale=False),
    "hatt_krp_gaussian": lambda a, b: hatt(
        a, b, rmax=RMAX, eps=EPS, sketch_type="KRP", noise_type="gaussian"
    ),
    "hatt_no_orth_sketch": lambda a, b: hatt(
        a, b, rmax=RMAX, eps=EPS, orthogonalize_sketch=False, normalize_compression=False
    ),
    "hatt_initial_guess": lambda a, b: hatt(a, b, initial_guess=a, rmax=RMAX, eps=EPS),
    "tci_qr": lambda a, b: tci([a, b], rmax=RMAX, eps=EPS, maxvol_selection="QR", verbose=False),
    "tci_open1": lambda a, b: tci([a, b], rmax=RMAX, eps=EPS, open_sites=1, verbose=False),
    "tci_open3": lambda a, b: tci([a, b], rmax=RMAX, eps=EPS, open_sites=3, verbose=False),
    "tci_raw": lambda a, b: tci(
        [a, b],
        rmax=RMAX,
        eps=EPS,
        skip_orthogonalization=True,
        stabilize_maxvol=False,
        extract_sweep_scale=False,
        verbose=False,
    ),
    "rsi_tt_rademacher": lambda a, b: rsi(
        [a, b], rmax=RMAX, eps=EPS, sketch_type="TT", noise_type="rademacher", verbose=False
    ),
    "rsi_open3_1sweep": lambda a, b: rsi(
        [a, b], rmax=RMAX, eps=EPS, open_sites=3, num_sweeps=1, verbose=False
    ),
    "rsi_raw": lambda a, b: rsi(
        [a, b],
        rmax=RMAX,
        eps=EPS,
        normalize_compression=False,
        extract_sweep_scale=False,
        verbose=False,
    ),
}


@pytest.mark.parametrize("name", list(OPTION_VARIANTS))
def test_op_options_stay_exact_with_loose_rank(name):
    a, b = _pair(1)
    ref = a.full() * b.full()
    assert _rel_error(OPTION_VARIANTS[name](a, b).full(), ref) < 1e-6


@pytest.mark.parametrize("method", ["tci", "rsi"])
def test_multi_factor_ops(method):
    """TCI and RSI multiply any number of TTs at once."""
    from helpers import rand_tt

    tts = [rand_tt([3, 4, 3, 2], 2, positive=True) for _ in range(3)]
    ref = tts[0].full() * tts[1].full() * tts[2].full()
    op = tci if method == "tci" else rsi
    assert _rel_error(op(tts, rmax=RMAX, eps=EPS, verbose=False).full(), ref) < 1e-6


# ---------------------------------------------------------------- hround_eliminate


@pytest.mark.parametrize("elim", [0, 2, 3])
def test_hround_eliminate_matches_exact(elim):
    from symtt.ops import hround_eliminate

    a, b = _pair(2)
    ref = (a.full() * b.full()).sum(dim=elim)
    out = hround_eliminate(a, b, elim_index=elim, rmax=RMAX, eps=EPS)
    assert len(out.cores) == len(a.cores) - 1
    assert _rel_error(out.full(), ref) < 1e-8


def test_hround_eliminate_truncates():
    from helpers import rand_tt
    from symtt.ops import hround_eliminate

    a, b = rand_tt([4] * 6, 5, positive=True), rand_tt([4] * 6, 5, positive=True)
    ref = (a.full() * b.full()).sum(dim=2)
    out = hround_eliminate(a, b, elim_index=2, rmax=4, eps=0.0)
    assert max(out.ranks) <= 4
    assert _rel_error(out.full(), ref) < 0.1


# ---------------------------------------------------------------- multiply edge cases


def test_multiply_single_factor_and_errors():
    from symtt import SymTensor
    from symtt.ops import multiply

    f = SymTensor(torch.rand(3, 4, dtype=torch.float64), ["x", "y"]).tt_svd(eps=0.0, double=True)
    single = multiply([f])
    assert single.names == f.names
    assert torch.equal(single.full().tensor, f.full().tensor)
    with pytest.raises(ValueError):
        multiply([])
    with pytest.raises(ValueError):
        multiply([f, f], method="nope")


def test_multiply_name_order():
    from symtt import SymTensor
    from symtt.ops import multiply

    f = SymTensor(torch.rand(3, 4, dtype=torch.float64), ["x", "y"]).tt_svd(eps=0.0, double=True)
    g = SymTensor(torch.rand(5, dtype=torch.float64), ["z"]).tt_svd(eps=0.0, double=True)
    res = multiply([f, g], method="exact", name_order=["z", "x", "y"])
    assert res.names == ["z", "x", "y"]
    ref = g.full().tensor[:, None, None] * f.full().tensor[None]
    assert torch.allclose(res.full().tensor, ref)
