"""Building blocks: truncated SVD, prrLDU / interpolative decomposition, maxvol, contract."""

import math

import pytest
import torch

from symtt.contract import contract
from symtt.linalg import (
    column_interpolative_prrldu,
    prrldu,
    robust_qr,
    robust_svd,
    truncated_svd,
)
from symtt.maxvol import maxvol, maxvol_pivots, maxvol_pivots_QRsurrogate, maxvol_rect


def _low_rank(n, m, r):
    return torch.randn(n, r, dtype=torch.float64) @ torch.randn(r, m, dtype=torch.float64)


# ---------------------------------------------------------------- SVD / QR


@pytest.mark.parametrize("use_randomized", [False, True])
def test_truncated_svd_exact_on_low_rank(use_randomized):
    x = _low_rank(40, 30, 4)
    u, s, vt, lost = truncated_svd(x, eps=1e-10, rmax=6, use_randomized=use_randomized)
    assert s.numel() == 4
    assert torch.allclose((u * s) @ vt, x, atol=1e-8)
    assert lost == pytest.approx(0.0, abs=1e-12)


def test_truncated_svd_rules():
    x = torch.rand(30, 30, dtype=torch.float64)
    norm2 = x.norm().item() ** 2
    # energy rule: lost energy <= eps^2 ||x||^2, and the reported loss is that energy
    for eps in (1e-1, 3e-1):
        u, s, vt, lost = truncated_svd(x, eps=eps, use_randomized=False)
        err2 = ((u * s) @ vt - x).norm().item() ** 2
        assert err2 <= eps**2 * norm2 * (1 + 1e-9)
        assert lost == pytest.approx(err2, rel=1e-8)
    # rank cap
    _, s, _, _ = truncated_svd(x, rmax=3)
    assert s.numel() == 3
    # singular-value rule
    _, s_all, _ = torch.linalg.svd(x)
    _, s, _, _ = truncated_svd(x, rtol=0.1, use_randomized=False)
    assert s.numel() == int((s_all >= 0.1 * s_all[0]).sum())


def test_robust_svd_and_qr_reconstruct():
    x = torch.randn(12, 7, dtype=torch.float64)
    u, s, vt = robust_svd(x)
    assert torch.allclose((u * s) @ vt, x, atol=1e-12)
    q, r = robust_qr(x)
    assert torch.allclose(q @ r, x, atol=1e-12)
    assert torch.allclose(q.T @ q, torch.eye(7, dtype=x.dtype), atol=1e-12)


# ---------------------------------------------------------------- prrLDU / ID


def test_prrldu_reconstructs_with_permutations():
    m = torch.randn(9, 7, dtype=torch.float64)
    L, d, U, row_inv, col_inv, rps, cps, err = prrldu(m)
    ldu = L @ torch.diag(d) @ U
    assert torch.allclose(m[rps][:, cps], ldu, atol=1e-12)
    assert torch.allclose(ldu[row_inv][:, col_inv], m, atol=1e-12)
    assert torch.allclose(torch.diagonal(L), torch.ones(d.numel(), dtype=m.dtype))
    assert torch.allclose(torch.diagonal(U), torch.ones(d.numel(), dtype=m.dtype))
    assert err == pytest.approx(0.0, abs=1e-12)


def test_prrldu_detects_rank_and_respects_rmax():
    m = _low_rank(20, 15, 3)
    _, d, _, _, _, _, _, _ = prrldu(m, eps=1e-10)
    assert d.numel() == 3
    _, d, _, _, _, _, _, err = prrldu(torch.randn(20, 15, dtype=torch.float64), rmax=4)
    assert d.numel() == 4 and err > 0


def test_column_interpolative_decomposition():
    m = _low_rank(20, 15, 3)
    c, z, cols, err = column_interpolative_prrldu(m, eps=1e-10)
    assert c.shape == (20, 3) and z.shape == (3, 15)
    assert torch.equal(c, m[:, cols])  # skeleton = actual columns of m
    assert torch.allclose(z[:, cols], torch.eye(3, dtype=m.dtype), atol=1e-10)
    assert torch.allclose(c @ z, m, atol=1e-8)


# ---------------------------------------------------------------- maxvol


@pytest.mark.parametrize("seed", range(20))
def test_maxvol_properties(seed):
    torch.manual_seed(seed)
    n, r = 30, 5
    a = torch.randn(n, r, dtype=torch.float64)
    idx, b = maxvol(a, e=1.05)
    assert len(set(idx.tolist())) == r  # distinct rows
    assert torch.allclose(b, a @ torch.linalg.inv(a[idx]), atol=1e-8)  # B = A A[I]^{-1}
    assert torch.allclose(b[idx], torch.eye(r, dtype=a.dtype), atol=1e-10)
    assert b.abs().max() <= 1.05 + 1e-9  # locally maximal volume


def test_maxvol_beats_random_volume():
    a = torch.randn(200, 6, dtype=torch.float64)
    idx, _ = maxvol(a)
    vol = torch.linalg.det(a[idx]).abs()
    rand_vols = [torch.linalg.det(a[torch.randperm(200)[:6]]).abs() for _ in range(200)]
    assert vol >= max(rand_vols)


def test_maxvol_rejects_wide_input():
    with pytest.raises(ValueError):
        maxvol(torch.randn(3, 5, dtype=torch.float64))


@pytest.mark.parametrize("seed", range(10))
def test_maxvol_rect_properties(seed):
    torch.manual_seed(seed)
    a = torch.randn(40, 4, dtype=torch.float64)
    idx, b = maxvol_rect(a, dr_min=2, dr_max=5)
    k = len(idx)
    assert 6 <= k <= 9
    assert len(set(idx.tolist())) == k
    assert b.shape == (40, k)
    assert torch.allclose(b @ a[idx], a, atol=1e-8)  # every row is a combination of the pivots
    assert torch.allclose(b[idx], torch.eye(k, dtype=a.dtype), atol=1e-10)


@pytest.mark.parametrize("pivots", [maxvol_pivots, maxvol_pivots_QRsurrogate])
def test_pivots_are_distinct_and_find_the_support(pivots):
    # A rank-3 matrix whose only nonzero rows are 3 of 30: any good pivoting picks them.
    a = torch.zeros(30, 3, dtype=torch.float64)
    support = [4, 17, 25]
    a[support] = torch.randn(3, 3, dtype=torch.float64)
    sel = pivots(a, 3)
    assert sorted(sel.tolist()) == support
    # More pivots than columns: still valid and distinct
    b = torch.randn(30, 4, dtype=torch.float64)
    sel = pivots(b, 7)
    assert len(sel) <= 7 and len(set(sel.tolist())) == len(sel)
    assert all(0 <= i < 30 for i in sel.tolist())
    # Fewer rows than requested: everything is returned
    assert sorted(pivots(torch.randn(5, 3, dtype=torch.float64), 8).tolist()) == list(range(5))


# ---------------------------------------------------------------- contract


def test_contract_multi_letter_names_and_backends():
    x = torch.randn(3, 4, dtype=torch.float64)
    y = torch.randn(4, 5, dtype=torch.float64)
    z = torch.randn(5, dtype=torch.float64)
    ref = torch.einsum("ab,bc,c->a", x, y, z)
    for backend in ("oe", "torch"):
        out = contract("left mid, mid right, right -> left", x, y, z, backend=backend)
        assert torch.allclose(out, ref)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7])
def test_contract_sliced_matches_unsliced(chunk_size):
    x = torch.randn(6, 4, 5, dtype=torch.float64)
    y = torch.randn(5, 4, 7, dtype=torch.float64)
    ref = contract("b i k, k i j -> b j", x, y)
    out = contract("b i k, k i j -> b j", x, y, slice_over=["b"], chunk_size=chunk_size)
    assert torch.allclose(out, ref)
    out = contract("b i k, k i j -> b j", x, y, slice_over=["b", "j"], chunk_size=[2, 3])
    assert torch.allclose(out, ref)
    # slicing over a summed index
    out = contract("b i k, k i j -> b j", x, y, slice_over=["k"], chunk_size=2)
    assert torch.allclose(out, ref)


def test_contract_scalar_output():
    x = torch.randn(4, 4, dtype=torch.float64)
    assert torch.allclose(contract("i j, i j ->", x, x), (x * x).sum())
    assert math.isfinite(contract("i i ->", x).item())


def _accelerators():
    devs = []
    if torch.cuda.is_available():
        devs.append("cuda")
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs or [pytest.param("none", marks=pytest.mark.skip(reason="needs a GPU device"))]


@pytest.mark.parametrize("device", _accelerators())
@pytest.mark.parametrize("chunk_size", [1, 2, 3])
def test_contract_falls_back_to_slicing_on_oom(device, chunk_size, monkeypatch):
    """On a device OOM, the contraction is redone slice by slice along `slice_over`.
    The OOM is simulated: any contraction touching an operand larger than a limit fails."""
    import symtt.contract as C

    real = C.oe.contract
    calls = {"oom": 0}

    def fake_contract(eq, *ts, **kw):
        if max(t.numel() for t in ts) > 30:
            calls["oom"] += 1
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(eq, *ts, **kw)

    monkeypatch.setattr(C.oe, "contract", fake_contract)
    x = torch.randn(6, 4, 5, dtype=torch.float32)
    y = torch.randn(5, 4, 7, dtype=torch.float32)
    ref = torch.einsum("bik,kij->bj", x, y)
    xd, yd = x.to(device), y.to(device)
    # slice over an output index (b) then a summed index (k)
    out = C.contract(
        "b i k, k i j -> b j", xd, yd, slice_over=["b", "k"], chunk_size=[chunk_size, 1]
    )
    assert calls["oom"] > 0, "the slicing fallback was not exercised"
    assert torch.allclose(out.cpu(), ref, atol=1e-4)
