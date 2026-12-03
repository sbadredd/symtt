"""TT: evaluation, arithmetic, rounding, scaling, orthogonalization, products."""

import math

import pytest
import torch

from symtt import TT, tt_inner, tt_svd
from symtt.base import batch_indexed_hadamard

from helpers import rand_tt, rel_err

DIMS = [3, 4, 2, 5]


def _random_indices(dims, n=20):
    return torch.stack([torch.randint(0, d, (n,)) for d in dims], dim=1)


def test_call_and_batch_eval_match_full():
    a = rand_tt(DIMS, 3)
    full = a.full()
    idx = _random_indices(DIMS)
    expected = full[tuple(idx.T)]
    assert torch.allclose(a(idx), expected)
    assert torch.allclose(a.batch_eval(idx), expected)
    assert torch.allclose(a(idx[0]), expected[0])


def test_sizes_and_dtypes():
    a = rand_tt(DIMS, 3)
    assert a.dims == DIMS
    assert a.physical_numel() == math.prod(DIMS)
    assert a.num_params() == sum(c.numel() for c in a.cores)
    assert a.float().dtype == torch.float32
    assert a.float().double().dtype == torch.float64
    assert a.to(torch.device("cpu")).device.type == "cpu"
    assert "TT" in repr(a) and str(a)


@pytest.mark.parametrize(
    "op",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: -a,
        lambda a, b: a + 2.5,
        lambda a, b: 2.5 + a,
        lambda a, b: a - 2.5,
        lambda a, b: 2.5 - a,
        lambda a, b: 3 * a,
        lambda a, b: a * 3,
    ],
)
def test_arithmetic_matches_dense(op):
    a, b = rand_tt(DIMS, 3), rand_tt(DIMS, 2)
    ref = op(a.full(), b.full())
    res = op(a, b)
    assert isinstance(res, TT)
    # Exact up to float64 round-off: no hidden compression or float32 detour.
    assert torch.allclose(res.full(), ref, atol=1e-12, rtol=1e-12)


def test_add_and_multiply_rank_growth():
    a, b = rand_tt(DIMS, 3), rand_tt(DIMS, 2)
    assert max((a + b).ranks) == 5
    assert max((a * b).ranks) == 6


def test_incompatible_shapes_raise():
    with pytest.raises(ValueError):
        rand_tt(DIMS, 2) + rand_tt([3, 4, 2, 6], 2)
    with pytest.raises(ValueError):
        rand_tt(DIMS, 2) * rand_tt([3, 4, 2, 6], 2)


def test_round_recovers_redundant_rank_exactly():
    """a + a has rank 2r but equals 2a: rounding must give back rank r with no error."""
    a = rand_tt(DIMS, 3)
    doubled = a + a
    rounded, _ = doubled.round(eps=1e-12)
    assert max(rounded.ranks) == 3
    assert rel_err(rounded.full(), 2 * a.full()) < 1e-10


def test_round_respects_rmax_and_eps():
    a = rand_tt([4] * 6, 8)
    for rmax in (1, 2, 5):
        rounded, _ = a.round(rmax=rmax)
        assert max(rounded.ranks) <= rmax
    loose, reported = a.round(eps=0.1)
    actual = rel_err(loose.full(), a.full())
    assert actual <= math.sqrt(len(a.cores) - 1) * 0.1 + 1e-9  # eps applies per SVD step
    assert math.isclose(reported, actual, rel_tol=1e-6)  # returned error is the true one
    assert max(loose.ranks) < 8
    # rmax given per bond
    rounded, _ = a.round(rmax=[1, 2, 3, 3, 2, 1, 1])
    assert all(r <= m for r, m in zip(rounded.ranks, [1, 2, 3, 3, 2, 1, 1]))


def test_tt_svd_error_bound():
    x = torch.rand(6, 5, 4, 3, dtype=torch.float64)
    for eps in (1e-1, 1e-3, 1e-12):
        tt, reported = tt_svd(x, eps=eps)
        actual = rel_err(tt.full(), x)
        assert actual <= math.sqrt(x.ndim - 1) * eps + 1e-12  # eps applies per SVD step
        assert math.isclose(reported, actual, rel_tol=1e-6, abs_tol=1e-12)
    tt, _ = tt_svd(x, rmax=2)
    assert max(tt.ranks) <= 2


def test_extract_scale_and_reinject_do_not_mutate():
    a = rand_tt(DIMS, 3) * 1e3
    before = [c.clone() for c in a.cores]
    scaled, log_scale = a.extract_scale()
    assert all(torch.equal(c, d) for c, d in zip(before, a.cores)), "original TT was modified"
    assert all(c.abs().max() <= 1 + 1e-12 for c in scaled.cores)
    assert rel_err(scaled.full() * log_scale.exp(), a.full()) < 1e-12
    assert rel_err(scaled.reinject_log_scale(log_scale).full(), a.full()) < 1e-12


@pytest.mark.parametrize("direction", ["left", "right"])
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(extract_scale=True),  # orthonormal, scale returned
        dict(extract_scale=False, distribute_scale=False),  # plain QR sweep
        dict(),  # default: scale spread evenly over the cores -> orthonormal up to a constant
    ],
)
def test_orthogonalize(direction, kwargs):
    a = rand_tt(DIMS, 3) * 50.0
    before = [c.clone() for c in a.cores]
    q, log_scale = a.orthogonalize(direction=direction, **kwargs)
    assert all(torch.equal(c, d) for c, d in zip(before, a.cores)), "original TT was modified"
    assert rel_err(q.full() * log_scale.exp(), a.full()) < 1e-12
    if not kwargs.get("extract_scale", False):
        assert log_scale.item() == 0.0
    # All cores but the last (left) / first (right) are orthonormal (up to a constant).
    cores = q.cores[:-1] if direction == "left" else q.cores[1:]
    for c in cores:
        r0, n, r1 = c.shape
        if direction == "left":
            m = c.reshape(r0 * n, r1)
            gram = m.T @ m
        else:
            m = c.reshape(r0, n * r1)
            gram = m @ m.T
        if kwargs == {}:
            gram = gram / gram[0, 0]
        assert torch.allclose(gram, torch.eye(gram.shape[0], dtype=m.dtype), atol=1e-12)


def test_orthogonalize_rejects_bad_direction():
    with pytest.raises(ValueError):
        rand_tt(DIMS, 2).orthogonalize(direction="up")


def test_tt_inner_matches_dense():
    tts = [rand_tt(DIMS, r) for r in (2, 3, 1)]
    for k in (1, 2, 3):
        ref = math.prod(t.full() for t in tts[:k]).sum()
        assert torch.allclose(tt_inner(tts[:k]), ref)


def test_batch_indexed_hadamard_matches_dense():
    tts = [rand_tt(DIMS, r) for r in (2, 3)]
    idx = _random_indices(DIMS)
    ref = (tts[0].full() * tts[1].full())[tuple(idx.T)]
    assert torch.allclose(batch_indexed_hadamard(tts, idx), ref)


def test_single_core_tt():
    a, b = rand_tt([5], 1), rand_tt([5], 1)
    assert torch.allclose((a + b).full(), a.full() + b.full())
    assert torch.allclose((a * b).full(), a.full() * b.full())
    q, _ = a.orthogonalize()
    assert torch.allclose(q.full(), a.full())
