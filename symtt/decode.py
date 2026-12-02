"""Decoding: finding high-value assignments of a symbolic tensor train."""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from symtt.symbolic import SymTT


def topk(
    stt: SymTT,
    k: int = 5,
    open_sites: int = 4,
) -> tuple[list[dict[str, int]], list[float]]:
    """Approximate top-k assignments of a SymTT (largest values) by beam search.

    Variables are decided ``open_sites`` at a time, in the TT's order. For each beam, the
    remaining TT is summed over the undecided variables, and the dense marginal over the open
    variables ranks candidate extensions. Exact when ``open_sites >= len(stt.names)``;
    otherwise a heuristic, best suited to nonnegative tensors (e.g. weighted model counts),
    where marginal mass is a meaningful guide.

    Beams sharing the same remaining sub-TT are grouped so each sub-TT is marginalized once,
    and per-group fan-out is capped so the number of candidates stays ~O(k).

    Args:
        stt: The tensor to decode.
        k: Number of top assignments to return (beam width).
        open_sites: Number of variables to handle at each step.

    Returns:
        ``(assignments, values)``: the k best assignments found (dicts name -> index) and
        their values, sorted largest-first.
    """

    beams: list[tuple[float, dict[str, int], SymTT]] = [(0.0, {}, stt)]

    chunks = [stt.names[i : i + open_sites] for i in range(0, len(stt.names), open_sites)]

    for names_to_sample in chunks:
        candidates: list[tuple[float, dict[str, int], SymTT]] = []

        # Group beams by the identity of their current SymTT to avoid
        # redundant marginalize + full computations.
        groups: dict[int, list[tuple[float, dict[str, int], SymTT]]] = defaultdict(list)
        scalar_beams: list[tuple[float, dict[str, int], torch.Tensor]] = []
        for score, assignment, current in beams:
            if isinstance(current, torch.Tensor):
                scalar_beams.append((score, assignment, current))
            else:
                groups[id(current)].append((score, assignment, current))

        for score, assignment, current in scalar_beams:
            candidates.append((current.item(), assignment, current))

        for _, group in groups.items():
            current = group[0][2]

            names_to_marginalize = [n for n in current.names if n not in names_to_sample]
            if names_to_marginalize:
                marginal = current.marginalize(names=names_to_marginalize)
            else:
                marginal = current
            assert isinstance(marginal, SymTT), (
                "Marginalizing all but the open variables should return a SymTT."
            )
            full = marginal.full()
            values = full.tensor.flatten()

            # Cap fan-out per group so total candidates stay ~O(k).
            fan_out = max(1, math.ceil(k / len(beams)))
            num = min(fan_out, values.numel())
            topk_vals, topk_idxs = torch.topk(values, num)

            for val, idx in zip(topk_vals, topk_idxs):
                named_indices = {
                    n: int(i.item())
                    for n, i in zip(
                        full.names,
                        torch.unravel_index(idx, full.tensor.shape),
                    )
                }
                next_tt = current(**named_indices)
                for _, assignment, _ in group:
                    new_assignment = {**assignment, **named_indices}
                    candidates.append((val.item(), new_assignment, next_tt))

        candidates.sort(key=lambda x: x[0], reverse=True)
        beams = candidates[:k]
    return [assignment for _, assignment, _ in beams], [value for value, _, _ in beams]
