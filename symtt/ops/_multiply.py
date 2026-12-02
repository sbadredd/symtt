"""One entry point for rank-controlled products of symbolic tensor trains."""

from __future__ import annotations

from functools import reduce
from typing import Literal, Sequence

from symtt.symbolic import SymTensor, SymTT, broadcast_factors

from ._hatt import hatt, hatt_iterative
from ._round import hround
from ._rsi import rsi
from ._tci import tci

Method = Literal["exact", "round", "hround", "hatt", "hatt_iterative", "tci", "rsi"]


def multiply(
    factors: Sequence[SymTT | SymTensor],
    method: Method = "hround",
    rmax: int = 1024,
    eps: float = 1e-10,
    name_order: list[str] | None = None,
    **kwargs,
) -> SymTT:
    """Element-wise product of symbolic tensors, recompressed to rank ``rmax``.

    Factors are first broadcast to the union of their variables (dense SymTensors are
    converted with TT-SVD), then multiplied with the chosen method:

    - ``"exact"``: plain Hadamard product, ranks multiply (no ``rmax``/``eps``).
    - ``"round"``: exact product followed by TT-Round. Simple, but forms the full-rank product.
    - ``"hround"``: TT-Round of the product computed site by site (:func:`hround`).
    - ``"hatt"`` / ``"hatt_iterative"``: randomized sketching (:func:`hatt`).
    - ``"tci"``: cross interpolation of all factors at once (:func:`tci`).
    - ``"rsi"``: randomized sketched interpolation of all factors at once (:func:`rsi`).

    Pairwise methods (``exact``, ``round``, ``hround``, ``hatt*``) fold the factors left to
    right, recompressing after each product; ``tci`` and ``rsi`` take all factors jointly.
    Extra keyword arguments are passed to the underlying routine.

    Args:
        factors: SymTTs and/or SymTensors to multiply.
        method: Recompression method, see above.
        rmax: Maximum TT rank of the result (and of intermediate products).
        eps: Relative truncation tolerance.
        name_order: Variable order of the result; defaults to first-appearance order.

    Returns:
        A SymTT over the union of the factors' variables.
    """
    if not factors:
        raise ValueError("multiply() needs at least one factor.")
    stts = [f.tt_svd() if isinstance(f, SymTensor) else f for f in factors]
    stts = broadcast_factors(stts, name_order=name_order)
    names = stts[0].names
    tts = [f.tt for f in stts]
    if len(tts) == 1:
        return stts[0]

    if method in ("tci", "rsi"):
        kwargs.setdefault("verbose", False)
        routine = tci if method == "tci" else rsi
        return SymTT(routine(tts, rmax=rmax, eps=eps, **kwargs), names)

    if method == "exact":
        pairwise = lambda a, b: a * b
    elif method == "round":
        pairwise = lambda a, b: (a * b).round(eps=eps, rmax=rmax, **kwargs)[0]
    elif method == "hround":
        pairwise = lambda a, b: hround(a, b, eps=eps, rmax=rmax, **kwargs)
    elif method == "hatt":
        pairwise = lambda a, b: hatt(a, b, rmax=rmax, eps=eps, **kwargs)
    elif method == "hatt_iterative":
        pairwise = lambda a, b: hatt_iterative(a, b, rmax=rmax, eps=eps, **kwargs)
    else:
        raise ValueError(f"Unknown method {method!r}.")
    return SymTT(reduce(pairwise, tts), names)


