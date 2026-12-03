"""TT-Round of a Hadamard product, computed site by site without forming the full-rank product.

The rounding (QR sweep + truncated SVD sweep) follows the TT-rounding algorithm of Oseledets.
The QR sweep orthogonalizes the two factors separately; their Hadamard product is then not
exactly orthonormal (the cores share the physical index), so the truncations are
quasi-optimal: exact without truncation, and within a small factor of optimal TT-rounding of
the explicit product when truncating. Orthogonalizing the product itself would cost
O((r_a r_b)^3) per core, which is what this routine avoids.
If you use this method, please cite the original paper(s).

References:
  - I. V. Oseledets. Tensor-Train Decomposition. SIAM J. Sci. Comput. 33(5), 2011.
    https://doi.org/10.1137/090752286
"""

from __future__ import annotations

import logging

import torch
from einops import rearrange
from tqdm import tqdm

from symtt.base import TT
from symtt.linalg import truncated_svd
from symtt.contract import contract

logger = logging.getLogger(__name__)


def hround(
    a: TT,
    b: TT,
    eps: float = 1e-6,
    rmax: int = 1024,
    verbose: bool = False,
    extract_scale: bool = True,
    compute_device: torch.device | None = None,
    rtol: float | None = None,
) -> TT:
    M = len(a.cores)
    assert a.compatible(b), "TT tensors must be compatible for hadamard rounding"
    storage_device = a.device
    compute_device = a.device if compute_device is None else compute_device
    # RtoL orthogonalization
    a, b = a.to(compute_device), b.to(compute_device)
    a, log_scale_a = a.orthogonalize(direction="right", extract_scale=extract_scale)
    b, log_scale_b = b.orthogonalize(direction="right", extract_scale=extract_scale)
    a, b = a.to(storage_device), b.to(storage_device)
    log_scale_a, log_scale_b = log_scale_a.to(storage_device), log_scale_b.to(storage_device)

    cores = []
    left = torch.ones(1, 1, 1, device=compute_device, dtype=a.dtype)  # left env
    for k in tqdm(range(M), desc="SVD sweep", disable=not verbose):
        Ak = a.cores[k].to(compute_device)
        Bk = b.cores[k].to(compute_device)
        n = Ak.shape[1]
        W = contract(
            "r_l ra_l rb_l, ra_l n ra_r, rb_l n rb_r -> r_l n ra_r rb_r",
            left,
            Ak,
            Bk,
            slice_over=["n", "r_l"],
            chunk_size=[1, 32],
        )
        W_flat = rearrange(W, "r_l n ra_r rb_r -> (r_l n) (ra_r rb_r)")
        if k < M - 1:
            U, s, Vt, _ = truncated_svd(W_flat, eps=eps, rmax=rmax, rtol=rtol)
            cores.append(rearrange(U, "(r_l n) r -> r_l n r", n=n).to(storage_device))
            left = torch.diag(s) @ Vt
            left = rearrange(left, "r (ra_r rb_r) -> r ra_r rb_r", ra_r=Ak.shape[2])
        else:
            cores.append(
                rearrange(W_flat, "(r_l n) one -> r_l n one", n=n, one=1).to(storage_device)
            )
    if extract_scale:
        avg_log_scale = (log_scale_a + log_scale_b) / M
        scale_factor = torch.exp(avg_log_scale)
        cores = [core * scale_factor for core in cores]
    return TT(cores)


def hround_eliminate(
    a: TT,
    b: TT,
    elim_index: int,
    eps: float = 1e-6,
    rmax: int = 1024,
    verbose: bool = False,
    extract_scale: bool = True,
    compute_device: torch.device | None = None,
    rtol: float | None = None,
) -> TT:
    """Rounded Hadamard product with one physical mode summed out during the sweep.

    Computes ``round(sum_{x_e} a * b)`` where ``e = elim_index``, returning a TT with
    ``M - 1`` cores. This is *not* the same as either of the two obvious compositions:

    * ``sum_e (round(a * b))`` -- i.e. `hround` then marginalize -- truncates while the
      eliminated mode is still open. SVD truncation then minimises the error of the whole
      product, weighting every slice of ``x_e`` equally, when all we need is one linear
      functional of them (their sum). The sum is far more compressible than the product,
      so this throws away exactly the wrong directions.
    * ``round(sum_e (a * b))`` -- form the exact product first -- is accurate but its
      ranks multiply (``r_a * r_b``), so it can be too large to materialise.

    Contracting ``x_e`` inside the sweep gives the accuracy of the second with the bounded
    memory of the first: the eliminated core (typically the largest, ``r_a r_b x n x
    r_a r_b``) is never formed, and every truncation *after* position ``e`` acts on the
    already-marginalised tensor, i.e. optimises the right objective.
    """
    M = len(a.cores)
    assert a.compatible(b), "TT tensors must be compatible for hadamard rounding"
    assert 0 <= elim_index < M, f"elim_index {elim_index} out of range for {M} cores"
    assert M > 1, "cannot eliminate the only mode of a TT"
    storage_device = a.device
    compute_device = a.device if compute_device is None else compute_device
    # RtoL orthogonalization (of each factor separately, as in `hround`)
    a, b = a.to(compute_device), b.to(compute_device)
    a, log_scale_a = a.orthogonalize(direction="right", extract_scale=extract_scale)
    b, log_scale_b = b.orthogonalize(direction="right", extract_scale=extract_scale)
    a, b = a.to(storage_device), b.to(storage_device)
    log_scale_a, log_scale_b = log_scale_a.to(storage_device), log_scale_b.to(storage_device)

    cores: list[torch.Tensor] = []
    left = torch.ones(1, 1, 1, device=compute_device, dtype=a.dtype)  # left env
    # Index whose emitted core closes the chain (trailing bond 1). When the eliminated
    # mode is last there is no such core in the loop -- every emitted core takes the SVD
    # path and the trailing `left` is absorbed afterwards.
    last = M - 1
    for k in tqdm(range(M), desc="SVD sweep (eliminate)", disable=not verbose):
        Ak = a.cores[k].to(compute_device)
        Bk = b.cores[k].to(compute_device)
        left = left.to(compute_device)
        n = Ak.shape[1]
        if k == elim_index:
            # Sum over the physical index instead of emitting a core: the mode's
            # (r_l, n, ra_r, rb_r) block is never materialised.
            left = torch.einsum("xab, anc, bnd -> xcd", left, Ak, Bk)
            continue
        W = contract(
            "r_l ra_l rb_l, ra_l n ra_r, rb_l n rb_r -> r_l n ra_r rb_r",
            left,
            Ak,
            Bk,
            slice_over=["n", "r_l"],
            chunk_size=[1, 32],
        )
        W_flat = rearrange(W, "r_l n ra_r rb_r -> (r_l n) (ra_r rb_r)")
        if k < last:
            U, s, Vt, _ = truncated_svd(W_flat, eps=eps, rmax=rmax, rtol=rtol)
            cores.append(rearrange(U, "(r_l n) r -> r_l n r", n=n).to(storage_device))
            left = torch.diag(s) @ Vt
            left = rearrange(left, "r (ra_r rb_r) -> r ra_r rb_r", ra_r=Ak.shape[2])
        else:
            # Final emitted core: keep the remaining bond, which is 1 unless the
            # eliminated mode was last (then `left` still has to be absorbed below).
            r_l = W.shape[0]
            cores.append(
                rearrange(W_flat, "(r_l n) r -> r_l n r", n=n, r_l=r_l).to(storage_device)
            )
    if elim_index == M - 1:
        # The trailing `left` (r_l, 1, 1) carries the summed last mode; absorb it.
        tail = left.reshape(left.shape[0], 1).to(storage_device)
        cores[-1] = torch.einsum("abc, cd -> abd", cores[-1], tail)
    if extract_scale:
        avg_log_scale = (log_scale_a + log_scale_b) / len(cores)
        scale_factor = torch.exp(avg_log_scale)
        cores = [core * scale_factor for core in cores]
    return TT(cores)
