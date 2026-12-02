"""symtt: symbolic (named-dimension) tensor trains in PyTorch.

- :class:`TT` — a plain tensor train (list of 3-way cores) with TT-SVD, rounding,
  Hadamard products, inner products and batched evaluation.
- :class:`SymTensor` / :class:`SymTT` — dense tensors and tensor trains whose dimensions
  carry *names*. Arithmetic between symbolic objects broadcasts over the union of names,
  inserting identity cores where a factor does not depend on a variable.
- :mod:`symtt.ops` — rank-controlled (recompressed) Hadamard products of TTs:
  TT-Round (SVD), HaTT (randomized sketch), TCI (cross interpolation), RSI (randomized
  sketched interpolation); :func:`symtt.ops.multiply` applies them to SymTTs.
- :mod:`symtt.inner_products` — (weighted, batched) inner products of several SymTTs without forming
  their product.
- :mod:`symtt.decode` — approximate top-k assignments by beam search.
"""

from . import decode, inner_products, ops
from .base import TT, tt_inner, tt_svd
from .inner_products import inner, weighted_inner
from .symbolic import SymTensor, SymTT, broadcast_factors

__version__ = "0.1.0"

__all__ = [
    "TT",
    "tt_svd",
    "tt_inner",
    "ops",
    "inner_products",
    "decode",
    "SymTensor",
    "SymTT",
    "broadcast_factors",
    "inner",
    "weighted_inner",
]
