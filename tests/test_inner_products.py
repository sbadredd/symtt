from __future__ import annotations

import pytest
import torch

from symtt import TT
from symtt.inner_products import inner, weighted_inner
from symtt.symbolic import SymTT


def _make_symtt(dims: list[int], names: list[str], rank: int = 4) -> SymTT:
    """Create a random SymTT with given dims, names, and uniform internal rank."""
    cores = []
    ranks = [1] + [rank] * (len(dims) - 1) + [1]
    for i, d in enumerate(dims):
        cores.append(torch.randn(ranks[i], d, ranks[i + 1]))
    return SymTT(TT(cores), names)


# ---------------------------------------------------------------------------
# inner tests
# ---------------------------------------------------------------------------


def test_inner_no_keep_names():
    """inner without keep_names should equal (tt1 * tt2).marginalize()."""
    stt1 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    stt2 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    var_order = ["a", "b", "c"]

    result = inner([stt1, stt2], var_order)
    ref = (stt1 * stt2).marginalize()
    assert torch.allclose(result, ref, atol=1e-4), f"inner={result}, ref={ref}"


def test_inner_keep_names():
    """inner with keep_names should equal (tt1*tt2).marginalize(other_names)."""
    stt1 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    stt2 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    var_order = ["a", "b", "c"]
    keep = ["b"]

    result = inner([stt1, stt2], var_order, keep_names=keep)
    product = stt1 * stt2
    ref_symtt = product.marginalize(["a", "c"])
    ref = ref_symtt.tt.full()
    assert result.shape == ref.shape, f"shapes differ: {result.shape} vs {ref.shape}"
    assert torch.allclose(result, ref, atol=1e-4), f"inner={result}, ref={ref}"


def test_inner_keep_multiple_names():
    """inner keeping two names."""
    stt1 = _make_symtt([3, 4, 5, 6], ["a", "b", "c", "d"])
    stt2 = _make_symtt([3, 4, 5, 6], ["a", "b", "c", "d"])
    var_order = ["a", "b", "c", "d"]
    keep = ["a", "c"]

    result = inner([stt1, stt2], var_order, keep_names=keep)
    product = stt1 * stt2
    ref_symtt = product.marginalize(["b", "d"])
    ref = ref_symtt.tt.full()
    # inner returns dims in var_order, product.marginalize keeps original order
    # both should have order [a, c] since that's the order in var_order and in the TT
    assert result.shape == ref.shape, f"shapes differ: {result.shape} vs {ref.shape}"
    assert torch.allclose(result, ref, atol=1e-3), f"max diff={(result - ref).abs().max()}"


# ---------------------------------------------------------------------------
# weighted_inner tests
# ---------------------------------------------------------------------------


def _uniform_probs(symtts: list[SymTT], var_order: list[str]) -> dict[str, torch.Tensor]:
    """Return weight-1 probabilities (unnormalized) for every variable."""
    named_dims = {}
    for stt in symtts:
        for n in stt.names:
            named_dims[n] = stt.dim_of_name(n)
    return {n: torch.ones(named_dims[n]) for n in var_order}


def _half_probs(symtts: list[SymTT], var_order: list[str]) -> dict[str, torch.Tensor]:
    """Return weight-0.5 probabilities for every variable."""
    named_dims = {}
    for stt in symtts:
        for n in stt.names:
            named_dims[n] = stt.dim_of_name(n)
    return {n: 0.5 * torch.ones(named_dims[n]) for n in var_order}


def test_weighted_inner_uniform_weights():
    """With all-ones weights, weighted_inner should equal inner."""
    stt1 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    stt2 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    var_order = ["a", "b", "c"]
    probs = _uniform_probs([stt1, stt2], var_order)

    ref = inner([stt1, stt2], var_order)

    m, s = weighted_inner([stt1, stt2], probs, var_order, extract_log_scale=True)
    result = m * s.exp()
    assert torch.allclose(result, ref, atol=1e-3), f"weighted={result}, ref={ref}"

    m2, s2 = weighted_inner([stt1, stt2], probs, var_order, extract_log_scale=False)
    assert torch.allclose(s2, torch.tensor(0.0), atol=1e-10), "s should be 0 when not extracting"
    assert torch.allclose(m2, ref, atol=1e-3), f"weighted(no scale)={m2}, ref={ref}"


def test_weighted_inner_half_weights():
    """With all-0.5 weights, result should be inner * 0.5^n_vars."""
    stt1 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    stt2 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    var_order = ["a", "b", "c"]
    probs = _half_probs([stt1, stt2], var_order)

    ref = inner([stt1, stt2], var_order)
    n_vars = len(var_order)
    expected = ref * 0.5**n_vars

    m, s = weighted_inner([stt1, stt2], probs, var_order, extract_log_scale=True)
    result = m * s.exp()
    assert torch.allclose(result, expected, atol=1e-3), f"weighted={result}, expected={expected}"

    m2, s2 = weighted_inner([stt1, stt2], probs, var_order, extract_log_scale=False)
    assert torch.allclose(m2, expected, atol=1e-3), f"weighted(no scale)={m2}, expected={expected}"


def test_weighted_inner_batch():
    """Batch dim=2: index 0 has all-1 weights, index 1 has all-0.5 weights."""
    stt1 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    stt2 = _make_symtt([3, 4, 5], ["a", "b", "c"])
    var_order = ["a", "b", "c"]
    n_vars = len(var_order)

    named_dims = {}
    for stt in [stt1, stt2]:
        for n in stt.names:
            named_dims[n] = stt.dim_of_name(n)

    # Build batched probs: shape (2, dim_of_name)
    probs = {}
    for n in var_order:
        d = named_dims[n]
        p = torch.stack([torch.ones(d), 0.5 * torch.ones(d)], dim=0)  # (2, d)
        probs[n] = p

    ref_scalar = inner([stt1, stt2], var_order)

    # With extract_log_scale=True
    m, s = weighted_inner([stt1, stt2], probs, var_order, extract_log_scale=True)
    result = m * s.exp()  # (2,)
    assert result.shape == (2,), f"Expected shape (2,), got {result.shape}"
    assert torch.allclose(result[0], ref_scalar, atol=1e-3), (
        f"batch[0]={result[0]}, ref={ref_scalar}"
    )
    expected_half = ref_scalar * 0.5**n_vars
    assert torch.allclose(result[1], expected_half, atol=1e-3), (
        f"batch[1]={result[1]}, expected={expected_half}"
    )

    # With extract_log_scale=False
    m2, s2 = weighted_inner([stt1, stt2], probs, var_order, extract_log_scale=False)
    result2 = m2  # s2 should be 0
    assert torch.allclose(result2[0], ref_scalar, atol=1e-3)
    assert torch.allclose(result2[1], expected_half, atol=1e-3)


def test_weighted_inner_uniform_keep_names():
    """With all-ones weights and keep_names, should match inner with keep_names."""
    # NOTE: avoid variable name "b" — it collides with the hardcoded einops batch dim
    # in weighted_inner's final rearrange patterns.
    stt1 = _make_symtt([3, 4, 5], ["x", "y", "z"])
    stt2 = _make_symtt([3, 4, 5], ["x", "y", "z"])
    var_order = ["x", "y", "z"]
    keep = ["y"]
    probs = _uniform_probs([stt1, stt2], var_order)

    ref = inner([stt1, stt2], var_order, keep_names=keep)

    m, s = weighted_inner([stt1, stt2], probs, var_order, keep_names=keep, extract_log_scale=True)
    result = m * s.exp()
    assert result.shape == ref.shape, f"shapes differ: {result.shape} vs {ref.shape}"
    assert torch.allclose(result, ref, atol=1e-3), f"max diff={(result - ref).abs().max()}"


def test_weighted_inner_batch_keep_names():
    """Batch + keep_names: batch 0 all-1, batch 1 all-0.5."""
    # NOTE: avoid variable name "b" — collides with einops batch dim in weighted_inner.
    stt1 = _make_symtt([3, 4, 5], ["x", "y", "z"])
    stt2 = _make_symtt([3, 4, 5], ["x", "y", "z"])
    var_order = ["x", "y", "z"]
    keep = ["y"]
    n_vars = len(var_order)

    named_dims = {n: stt1.dim_of_name(n) for n in var_order}
    probs = {}
    for n in var_order:
        d = named_dims[n]
        probs[n] = torch.stack([torch.ones(d), 0.5 * torch.ones(d)], dim=0)  # (2, d)

    ref = inner([stt1, stt2], var_order, keep_names=keep)  # shape (4,) for dim y

    # extract_log_scale=True
    m, s = weighted_inner([stt1, stt2], probs, var_order, keep_names=keep, extract_log_scale=True)
    result = m * s.exp()  # (2, 4)
    assert result.shape == (2, named_dims["y"]), f"shape={result.shape}"
    assert torch.allclose(result[0], ref, atol=1e-3)
    assert torch.allclose(result[1], ref * 0.5**n_vars, atol=1e-3)

    # extract_log_scale=False
    m2, s2 = weighted_inner(
        [stt1, stt2], probs, var_order, keep_names=keep, extract_log_scale=False
    )
    assert torch.allclose(m2[0], ref, atol=1e-3)
    assert torch.allclose(m2[1], ref * 0.5**n_vars, atol=1e-3)


# ---------------------------------------------------------------- training-loop variants


def _factors_and_probs(batch=(2, 3)):
    from helpers import rand_symtt

    factors = [
        rand_symtt({"a": 3, "b": 4}, 2, positive=True),
        rand_symtt({"b": 4, "c": 2, "d": 3}, 3, positive=True),
        rand_symtt({"a": 3, "d": 3}, 2, positive=True),
    ]
    var_order = ["a", "b", "c", "d"]
    dims = {"a": 3, "b": 4, "c": 2, "d": 3}
    probs = {
        n: torch.softmax(torch.randn(*batch, d, dtype=torch.float64), -1) for n, d in dims.items()
    }
    return factors, var_order, probs


def _dense_wmc(factors, var_order, probs):
    """Brute force: weighted sum of the product of the factors, per batch element."""
    from symtt.symbolic import SymTT

    prod = factors[0]
    for f in factors[1:]:
        prod = prod * f
    assert isinstance(prod, SymTT)
    full = prod.full().permute_names(var_order).tensor  # (a, b, c, d)
    return torch.einsum("abcd,...a,...b,...c,...d->...", full, *(probs[n] for n in var_order))


def test_weighted_inner_matches_brute_force():
    factors, var_order, probs = _factors_and_probs()
    m, s = weighted_inner(factors, probs, var_order)
    assert m.shape == (2, 3)
    assert torch.allclose(m * s.exp(), _dense_wmc(factors, var_order, probs))


def test_weighted_inner_loss_matches_weighted_inner():
    from symtt.inner_products import weighted_inner_loss

    factors, var_order, probs = _factors_and_probs()
    m1, s1 = weighted_inner(factors, probs, var_order)
    m2, s2 = weighted_inner_loss(factors, probs, var_order)
    assert torch.allclose(m1 * s1.exp(), m2 * s2.exp())


def test_prebroadcast_fast_path_matches():
    from symtt.inner_products import prebroadcast_for_inner, weighted_inner_loss

    factors, var_order, probs = _factors_and_probs()
    ref_m, ref_s = weighted_inner(factors, probs, var_order)
    prepared, order = prebroadcast_for_inner(factors, var_order + ["unused"])
    assert order == var_order  # names absent from every factor are dropped
    probs = {**probs, "unused": torch.rand(2, 3, 7)}  # extra keys are ignored
    for fn in (weighted_inner, weighted_inner_loss):
        m, s = fn(prepared, probs, order, skip_broadcast=True)
        assert torch.allclose(m * s.exp(), ref_m * ref_s.exp())


def test_weighted_inner_log_scale_avoids_underflow():
    """A product of many small numbers underflows float64 without the log-scale."""
    from helpers import rand_symtt

    names = {f"v{i}": 2 for i in range(400)}
    f = rand_symtt(names, 1, positive=True)
    f = type(f)(type(f.tt)([c * 1e-3 / c.abs().max() for c in f.tt.cores]), f.names)
    probs = {n: torch.full((2,), 0.5, dtype=torch.float64) for n in names}
    m, s = weighted_inner([f], probs, list(names))
    assert torch.isfinite(s) and m != 0
    assert s.item() < -2000  # true value ~ 1e-1200, far below float64's range


def test_weighted_inner_requires_all_weights():
    factors, var_order, probs = _factors_and_probs()
    del probs["c"]
    with pytest.raises(AssertionError):
        weighted_inner(factors, probs, var_order)


def test_inner_marginalizes_private_variables():
    """Variables owned by a single factor are summed out before the joint sweep."""
    from helpers import rand_symtt

    f = rand_symtt({"a": 3, "b": 4}, 2)
    g = rand_symtt({"c": 2}, 1)  # disjoint from f
    ref = f.full().tensor.sum() * g.full().tensor.sum()
    assert torch.allclose(inner([f, g], ["a", "b", "c"]), ref)
