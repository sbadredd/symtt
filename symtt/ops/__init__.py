"""Recompressed Hadamard products of tensor trains.

All routines take compatible TTs (same mode sizes) and return a TT approximating their
element-wise product with ranks capped by ``rmax`` and relative tolerance ``eps``.

- :func:`multiply` -- convenience entry point on *symbolic* TTs: broadcasts the factors to
  their joint variables and dispatches to one of the routines below. Start here.

- :func:`hround` — TT-Round: exact product followed by SVD-based rounding, done site by site
  without materializing the full-rank product.
- :func:`hround_eliminate` — TT-Round that also sums out given sites on the fly.
- :func:`hatt` / :func:`hatt_iterative` — HaTT: randomized TT sketching of the product,
  optionally refined from an initial guess.
- :func:`tci` — cross interpolation (maxvol) of the product of any number of TTs.
- :func:`rsi` — randomized sketched interpolation with alternating sweeps.
"""

from ._multiply import multiply
from ._hatt import hatt, hatt_iterative
from ._round import hround, hround_eliminate
from ._rsi import rsi
from ._tci import tci

__all__ = [
    "hatt",
    "hatt_iterative",
    "hround",
    "hround_eliminate",
    "multiply",
    "rsi",
    "tci",
]
