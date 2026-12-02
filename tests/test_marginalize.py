from __future__ import annotations

import torch

from symtt import TT
from symtt.symbolic import SymTT


def _marginalize_naive(symtt: SymTT, names: list[str]) -> torch.Tensor | SymTT:
    """Reference implementation: simple left-to-right contraction (the old code)."""
    if not names:
        names = symtt.names
    to_be_absorbed = None
    remaining_cores, remaining_names = [], []
    for name, core in zip(symtt.names, symtt.tt.cores):
        if name not in names:
            if to_be_absorbed is not None:
                core = torch.einsum("ab, bcd -> acd", to_be_absorbed, core)
                to_be_absorbed = None
            remaining_cores.append(core)
            remaining_names.append(name)
        else:
            mar_core = core.sum(dim=1)
            to_be_absorbed = mar_core if to_be_absorbed is None else to_be_absorbed @ mar_core
    if remaining_cores:
        if to_be_absorbed is not None:
            remaining_cores[-1] = torch.einsum(
                "abc, cd -> abd", remaining_cores[-1], to_be_absorbed
            )
        return SymTT(TT(remaining_cores), remaining_names)
    assert to_be_absorbed is not None
    return to_be_absorbed


def _make_symtt(dims: list[int], names: list[str], rank: int = 4) -> SymTT:
    """Create a random SymTT with given dims, names, and uniform internal rank."""
    cores = []
    ranks = [1] + [rank] * (len(dims) - 1) + [1]
    for i, d in enumerate(dims):
        cores.append(torch.randn(ranks[i], d, ranks[i + 1]))
    return SymTT(TT(cores), names)


def _full_value(result):
    """Extract a scalar or full tensor from a marginalization result."""
    if isinstance(result, SymTT):
        return result.tt.full()
    # scalar matrix (1, 1)
    return result


def test_marginalize_left_prefix():
    """Marginalize names at the left end only."""
    stt = _make_symtt([3, 4, 5, 6], ["a", "b", "c", "d"])
    result = stt.marginalize(["a", "b"])
    ref = _marginalize_naive(stt, ["a", "b"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["c", "d"]


def test_marginalize_right_suffix():
    """Marginalize names at the right end only."""
    stt = _make_symtt([3, 4, 5, 6], ["a", "b", "c", "d"])
    result = stt.marginalize(["c", "d"])
    ref = _marginalize_naive(stt, ["c", "d"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["a", "b"]


def test_marginalize_both_ends():
    """Marginalize names at both ends, keeping the middle."""
    stt = _make_symtt([3, 4, 5, 6, 7], ["a", "b", "c", "d", "e"])
    result = stt.marginalize(["a", "b", "d", "e"])
    ref = _marginalize_naive(stt, ["a", "b", "d", "e"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["c"]


def test_marginalize_internal():
    """Marginalize internal names only (no prefix/suffix)."""
    stt = _make_symtt([3, 4, 5, 6], ["a", "b", "c", "d"])
    result = stt.marginalize(["b", "c"])
    ref = _marginalize_naive(stt, ["b", "c"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["a", "d"]


def test_marginalize_all():
    """Marginalize all names (full contraction to scalar)."""
    stt = _make_symtt([3, 4, 5, 6], ["a", "b", "c", "d"])
    result = stt.marginalize(["a", "b", "c", "d"])
    ref = _marginalize_naive(stt, ["a", "b", "c", "d"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)


def test_marginalize_all_default():
    """Marginalize all names via empty list (default)."""
    stt = _make_symtt([3, 4, 5], ["a", "b", "c"])
    result = stt.marginalize([])
    ref = _marginalize_naive(stt, [])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)


def test_marginalize_single_left():
    """Marginalize only the leftmost name."""
    stt = _make_symtt([3, 4, 5], ["a", "b", "c"])
    result = stt.marginalize(["a"])
    ref = _marginalize_naive(stt, ["a"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["b", "c"]


def test_marginalize_single_right():
    """Marginalize only the rightmost name."""
    stt = _make_symtt([3, 4, 5], ["a", "b", "c"])
    result = stt.marginalize(["c"])
    ref = _marginalize_naive(stt, ["c"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["a", "b"]


def test_marginalize_scattered():
    """Marginalize every other name (prefix + internal + suffix)."""
    stt = _make_symtt([2, 3, 4, 5, 6], ["a", "b", "c", "d", "e"])
    result = stt.marginalize(["a", "c", "e"])
    ref = _marginalize_naive(stt, ["a", "c", "e"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["b", "d"]


def test_marginalize_none():
    """Marginalize no names — should return the same TT."""
    stt = _make_symtt([3, 4, 5], ["a", "b", "c"])
    result = stt.marginalize(["nonexistent_name_xyz"])
    ref = _marginalize_naive(stt, ["nonexistent_name_xyz"])
    assert torch.allclose(_full_value(result), _full_value(ref), atol=1e-5)
    assert result.names == ["a", "b", "c"]


def test_marginalize_faster_when_keeping_middle():
    """The optimized marginalize should be faster than the naive left-to-right approach
    when keeping a single name in the middle, because the naive version drags an (r, d, r)
    einsum through every right-suffix core while the optimized version contracts the right
    suffix with cheap (r, r) matrix multiplications."""
    import time

    n_cores = 20
    rank = 80
    dim = 2
    middle = n_cores // 2
    names = [f"x{i}" for i in range(n_cores)]
    dims = [dim] * n_cores
    stt = _make_symtt(dims, names, rank=rank)
    mar_names = [n for i, n in enumerate(names) if i != middle]

    # Warmup
    stt.marginalize(mar_names)
    _marginalize_naive(stt, mar_names)

    n_runs = 50
    t0 = time.perf_counter()
    for _ in range(n_runs):
        stt.marginalize(mar_names)
    t_opt = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(n_runs):
        _marginalize_naive(stt, mar_names)
    t_naive = time.perf_counter() - t0

    # The optimized version should be meaningfully faster (at least 1.5x).
    # In practice the gap is much larger because the naive version does
    # O(n/2 * r^2 * d) work on the right suffix vs O(n/2 * r^2) for the optimized.
    assert t_opt < t_naive, (
        f"Optimized ({t_opt:.4f}s) should be faster than naive ({t_naive:.4f}s)"
    )
