import torch

from symtt import TT, SymTT


def rand_tt(dims, rank, dtype=torch.float64, positive=False) -> TT:
    """Random TT with the given mode sizes and a uniform internal rank."""
    ranks = [1] + [rank] * (len(dims) - 1) + [1]
    sample = torch.rand if positive else torch.randn
    return TT([sample(ranks[i], n, ranks[i + 1], dtype=dtype) for i, n in enumerate(dims)])


def rand_symtt(named_dims: dict[str, int], rank: int, positive=False) -> SymTT:
    return SymTT(rand_tt(list(named_dims.values()), rank, positive=positive), list(named_dims))


def rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    return ((x - ref).norm() / ref.norm()).item()
