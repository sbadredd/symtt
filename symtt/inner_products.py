"""Inner products of several symbolic tensor trains, optionally weighted.

All functions contract a *list* of SymTTs jointly, site by site, without ever forming their
Hadamard product: the cost per site is that of contracting one core of each factor.

- :func:`inner` -- plain inner product, optionally keeping some variables as output axes.
- :func:`weighted_inner` -- weighted model count with **batched** weights: each variable
  gets a ``(..., dim)`` weight tensor, so one call evaluates a whole batch of weightings
  (e.g. a mini-batch of network predictions). Returns a mantissa / log-scale pair to avoid
  under/overflow, and can keep variables as output axes (marginals).
- :func:`weighted_inner_loss` -- the same with no kept variables, specialised for
  training losses.
- :func:`prebroadcast_for_inner` -- broadcast once, reuse across many weighted calls.

Compared with :meth:`SymTT.marginalize` (``weights=``) on a single TT: both give the same
value; ``marginalize`` is a bit faster for one weighting, ``weighted_inner`` is much faster
for a batch of weightings (one sweep instead of a Python loop). Variables kept by
``weighted_inner`` come out as *dense* axes (and must be given weights too, e.g. ones),
whereas ``marginalize`` returns a SymTT over the kept variables, which stays compressed.
"""

from __future__ import annotations

import torch
from einops import rearrange, repeat

from symtt.contract import contract
from symtt.symbolic import SymTT, broadcast_factors


def inner(
    symtts: list[SymTT], var_order: list[str], keep_names: list[str] | None = None
) -> torch.Tensor:
    """Broadcast and compute the inner product of a list of TT tensors.

    If `keep_names` is None, returns a scalar tensor.
    Otherwise, a tensor with shape (dim of keep_names[0], dim of keep_names[1], ...).
    """
    if not all(isinstance(stt, SymTT) for stt in symtts):
        raise ValueError("Inputs must be SymTT instances.")
    var_order = [n for n in var_order if any(n in stt.names for stt in symtts)]
    keep_names = [] if keep_names is None else keep_names
    assert all(n in var_order for n in keep_names), "Can only keep_names appearing in the TTs"
    mar_symtts: list[SymTT] = []
    device, dtype = symtts[0].device, symtts[0].dtype
    aggregate: torch.Tensor = torch.tensor(1.0, device=device, dtype=dtype)
    for i, stt in enumerate(symtts):
        others = symtts[:i] + symtts[i + 1 :]
        can_marginalize = [
            n
            for n in stt.names
            if (all(n not in other.names for other in others) and n not in keep_names)
        ]
        mar_stt = stt.marginalize(can_marginalize) if can_marginalize else stt
        if isinstance(mar_stt, torch.Tensor):
            aggregate *= mar_stt.squeeze()
        else:
            mar_symtts.append(mar_stt)
    if not mar_symtts:
        return aggregate
    mar_symtts = broadcast_factors(mar_symtts, var_order)
    assert all(stt.names == mar_symtts[0].names for stt in mar_symtts)
    assert all(stt.tt.compatible(mar_symtts[0].tt) for stt in mar_symtts)
    remaining_names = mar_symtts[0].names
    named_dims = {n: mar_symtts[0].dim_of_name(n) for n in remaining_names}
    aggregate = aggregate.unsqueeze(0)  # (,) -> (K,) add a batch dim for the kept names
    for i, name in enumerate(remaining_names):
        cores = [stt.tt.cores[i] for stt in mar_symtts]
        M = len(cores)
        # "K p1 p2 ... pM, p1 N q1, p2 N q2, ..., pM N qM -> K N q1 q2 ... qM"
        pattern_left = (
            " ".join(["K"] + [f"p{i}" for i in range(M)])
            + ", "
            + ", ".join([f"p{i} N q{i}" for i in range(M)])
        )
        pattern_right = " ".join(["K", "N"] + [f"q{i}" for i in range(M)])
        pattern = pattern_left + " -> " + pattern_right
        ps = [c.shape[0] for c in cores]
        X = aggregate.reshape([aggregate.shape[0]] + ps)  # (K, p1, ..., pM)
        aggregate = contract(pattern, X, *cores)
        aggregate = rearrange(aggregate, "K N ... -> K N (...)")  # (K, N, q1*...*qM)
        if name in keep_names:
            # move name in batch size
            aggregate = rearrange(aggregate, "K N Q -> (K N) Q")
        else:
            aggregate = aggregate.sum(1)  # (K, q1*...*qM)
    aggregate = aggregate.squeeze(1)  # (K, 1) -> (K,)
    if keep_names:
        keep_names_dims = {n: named_dims[n] for n in keep_names}
        ordered_keep_names = [n for n in var_order if n in keep_names]
        aggregate = rearrange(
            aggregate,
            f"({' '.join(ordered_keep_names)}) -> {' '.join(keep_names)}",
            **keep_names_dims,
        )
    else:
        aggregate = aggregate.squeeze(0)  # (K,) -> (,)
    return aggregate


def prebroadcast_for_inner(
    symtts: list[SymTT], var_order: list[str]
) -> tuple[list[SymTT], list[str]]:
    """Pre-broadcast a list of SymTTs so they share names equal to a filtered `var_order`.

    Returns ``(broadcast_symtts, pair_var_order)``. Pass the result to
    `weighted_inner` with ``skip_broadcast=True`` to amortize the broadcast cost
    when the same factor list is reused across many calls (e.g. training steps).
    """
    pair_var_order = [n for n in var_order if any(n in stt.names for stt in symtts)]
    broadcast_symtts = broadcast_factors(symtts, pair_var_order)
    return broadcast_symtts, pair_var_order


def weighted_inner(
    symtts: list[SymTT],
    named_probs: dict[str, torch.Tensor],
    var_order: list[str],
    keep_names: list[str] | None = None,
    extract_log_scale: bool = True,
    skip_broadcast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Broadcast and compute the inner product of a list of TT tensors, weighted by probabilities.

    Args:
        symtts: List of SymTT tensors to compute the inner product of.
        named_probs: Dict mapping dimension names to tensors of probabilities.
            Each tensor should have shape (..., dim_of_name).
            Assumed to sum to 1 along the last dimension (not checked).
            Extra keys (names not appearing in any of `symtts`) are ignored, so the same
            superset dict can be reused across calls — useful for `torch.compile`.
        var_order: Order of variable names to use for broadcasting.
        keep_names: List of variable names to keep in the output tensor.
        extract_log_scale: Whether to extract a log scaling term to prevent overflow/underflow.
            If False, the returned log-scaling term `s` will be a tensor of 0.0 and the result
            will be concentrated in the mantissa `m`.
        skip_broadcast: If True, assume `symtts` were already produced by
            `prebroadcast_for_inner(symtts, var_order)` (so all share names equal to
            `var_order` in that order) and skip the per-call filter + broadcast.

    Returns:
        Two tensors (m, s) where m is the mantissa of the result, s is a log scaling term.
        They have shape (...,) is `keep_names` is None, otherwise shape
        (..., dim_of_keep_names[0], dim_of_keep_names[1], ...).
        You can get
        (i) the real result as x = m*s.exp()
        (ii) the signed log_result as log_abs_x = m.abs().log() + s and sign_x = m.sign()
        (iii) the product of two results (m1, s1) and (m2, s2) as (m1*m2, s1+s2).
    """
    if not all(isinstance(stt, SymTT) for stt in symtts):
        raise ValueError("Inputs must be SymTT instances.")
    if not skip_broadcast:
        var_order = [n for n in var_order if any(n in stt.names for stt in symtts)]
    keep_names = [] if keep_names is None else keep_names
    assert all(n in var_order for n in keep_names), "Can only keep_names appearing in the TTs"
    assert all(n in named_probs for n in var_order), (
        "Must provide weights for all variable names in the tts"
    )
    device, dtype = symtts[0].device, symtts[0].dtype
    if not skip_broadcast:
        symtts = broadcast_factors(symtts, var_order)
    named_dims = {n: symtts[0].dim_of_name(n) for n in var_order}
    # keep the leading shape for broadcasting at the end
    ellipsis_shape = named_probs[var_order[0]].shape[:-1]
    # flatten in batch shape for easier broadcasting
    m = torch.ones(ellipsis_shape, device=device, dtype=dtype).flatten()  # (b,)
    s = torch.zeros(ellipsis_shape, device=device, dtype=dtype).flatten()  # (b,)
    m = m.unsqueeze(-1)  # (b, K) prepare a dim for the kept names
    s = s.unsqueeze(-1)  # (b, K)
    # prepare p1 p2 ... pM dims for the core contraction of the mantissa
    M = len(symtts)
    for _ in range(M):
        m = m.unsqueeze(-1)

    for i, name in enumerate(var_order):
        cores = [stt.tt.cores[i] for stt in symtts]
        probs = named_probs[name].reshape(-1, named_dims[name])  # (b, N)
        # If keep name: b K p1 p2 pM, p1 N q1, p2 N q2, pM N qM, b N -> b K N q1 q2 qM
        # Else: ... -> b K q1 q2 qM (with N summed out)
        pattern_left = (
            " ".join(["b", "K"] + [f"p{i}" for i in range(M)])
            + ", "
            + ", ".join([f"p{i} N q{i}" for i in range(M)])
            + ", b N"
        )
        if name in keep_names:
            pattern_right = " ".join(["b", "K", "N"] + [f"q{i}" for i in range(M)])
        else:
            pattern_right = " ".join(["b", "K"] + [f"q{i}" for i in range(M)])
        pattern = pattern_left + " -> " + pattern_right
        # m = contract(pattern, m, *cores, probs, slice_over=["b", "K"], chunk_size=8)
        m = contract(pattern, m, *cores, probs, backend="torch")
        if name in keep_names:
            m = rearrange(m, "b K N ... -> b (K N) ...")
            s = repeat(s, "b K -> b K N", N=named_dims[name])
            s = rearrange(s, "b K N -> b (K N)")
        if extract_log_scale:
            qmax = rearrange(m, "b K ... -> b K (...)").abs().amax(dim=-1)
            q_scale = qmax.clamp(min=1e-30)
            s = s + q_scale.log()
            # unsqueeze to broadcast over trailing core-rank dims
            for _ in range(M):
                q_scale = q_scale.unsqueeze(-1)
            m = m / q_scale
    m = rearrange(m, "b K ... -> b K (...)").squeeze(-1)  # b K q1 q2 qM -> b K
    if keep_names:
        names_in_order = [n for n in var_order if n in keep_names]
        keep_dims = {n: named_dims[n] for n in keep_names}
        m = rearrange(
            m,
            f"b ({' '.join(names_in_order)}) -> b {' '.join(keep_names)}",
            **keep_dims,
        )
        s = rearrange(
            s,
            f"b ({' '.join(names_in_order)}) -> b {' '.join(keep_names)}",
            **keep_dims,
        )
    else:
        m = m.squeeze(1)  # (b, 1) -> (b,)
        s = s.squeeze(1)  # (b, 1) -> (b,)
    name_shapes = m.shape[1:]  # shapes of the kept names
    m = m.reshape(ellipsis_shape + name_shapes)  # restore leading shape
    s = s.reshape(ellipsis_shape + name_shapes)
    return m, s


def weighted_inner_loss(
    symtts: list[SymTT],
    named_probs: dict[str, torch.Tensor],
    var_order: list[str],
    skip_broadcast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Specialized loss-path version of `weighted_inner`.

    Equivalent to `weighted_inner(..., keep_names=None, extract_log_scale=True)` but
    with the dead branches stripped — purely a `torch.compile`-trace-time win, since
    Dynamo doesn't have to symbolically prove the `keep_names` / `extract_log_scale`
    conditions are constant across the per-var loop.

    Returns ``(m, s)`` with shape ``ellipsis_shape`` (e.g. ``(batch,)``) such that the
    weighted inner product equals ``m * s.exp()`` (mantissa carries sign).
    """
    if not all(isinstance(stt, SymTT) for stt in symtts):
        raise ValueError("Inputs must be SymTT instances.")
    if not skip_broadcast:
        var_order = [n for n in var_order if any(n in stt.names for stt in symtts)]
    assert all(n in named_probs for n in var_order), (
        "Must provide weights for all variable names in the tts"
    )
    device, dtype = symtts[0].device, symtts[0].dtype
    if not skip_broadcast:
        symtts = broadcast_factors(symtts, var_order)
    named_dims = {n: symtts[0].dim_of_name(n) for n in var_order}
    ellipsis_shape = named_probs[var_order[0]].shape[:-1]
    m = torch.ones(ellipsis_shape, device=device, dtype=dtype).flatten()  # (b,)
    s = torch.zeros(ellipsis_shape, device=device, dtype=dtype).flatten()  # (b,)
    m = m.unsqueeze(-1)  # (b, K=1)
    s = s.unsqueeze(-1)  # (b, K=1)
    M = len(symtts)
    for _ in range(M):
        m = m.unsqueeze(-1)  # (b, K=1, p1=1, ..., pM=1)

    # Pattern is identical for every var iteration since keep_names is empty —
    # build it once outside the loop.
    pattern_left = (
        " ".join(["b", "K"] + [f"p{i}" for i in range(M)])
        + ", "
        + ", ".join([f"p{i} N q{i}" for i in range(M)])
        + ", b N"
    )
    pattern_right = " ".join(["b", "K"] + [f"q{i}" for i in range(M)])
    pattern = pattern_left + " -> " + pattern_right

    for i, name in enumerate(var_order):
        cores = [stt.tt.cores[i] for stt in symtts]
        probs = named_probs[name].reshape(-1, named_dims[name])  # (b, N)
        m = contract(pattern, m, *cores, probs, backend="torch")
        # rescale m so amax along q dims is 1, accumulate scale in s
        qmax = rearrange(m, "b K ... -> b K (...)").abs().amax(dim=-1)
        q_scale = qmax.clamp(min=1e-30)
        s = s + q_scale.log()
        for _ in range(M):
            q_scale = q_scale.unsqueeze(-1)
        m = m / q_scale

    # All q dims are 1 after the loop (right-rank of last cores), so flatten + squeeze.
    m = rearrange(m, "b K ... -> b K (...)").squeeze(-1)  # (b, K=1)
    m = m.squeeze(1)  # (b,)
    s = s.squeeze(1)  # (b,)
    return m.reshape(ellipsis_shape), s.reshape(ellipsis_shape)
