from __future__ import annotations

import sys

import numpy as np
import torch


def truncated_svd(
    X: torch.Tensor,
    eps: float = 1e-6,
    rmax: int = sys.maxsize,
    use_randomized: bool = True,
    rtol: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Perform a truncated SVD on the input matrix X.

    Two rank rules are available. The default is the **relative-energy** rule: keep the
    smallest ``r`` with ``sum_{i>r} s_i^2 <= eps^2 * sum_i s_i^2``. Passing ``rtol``
    switches to the **singular-value** rule instead: keep every direction with
    ``s_i >= rtol * s_0``.

    The two agree on well-conditioned spectra, and the energy rule is the right default
    -- it bounds the Frobenius error of the approximation directly, which is what a TT
    rounding sweep wants. The singular-value rule exists for one situation the energy
    rule cannot express: because ``eps`` enters *squared*, ``sum_{i>r} s_i^2`` loses any
    term below ``machine_eps`` relative to the total, so no ``eps`` smaller than
    ``sqrt(machine_eps)`` (1.5e-8 in float64, 3.4e-4 in float32) has any effect. A
    constraint whose entire content sits at ``s_i/s_0 ~ 1e-10`` -- a rare-event
    indicator, e.g. a long banned string over a large alphabet, see
    ``experiments/toxicity/README.md`` -- is therefore unreachable by *any* ``eps``.
    ``rtol`` compares singular values directly and so resolves down to ``machine_eps``.

    Prefer the default unless you have specifically established that you are in that
    regime; the singular-value rule gives no Frobenius error bound and generally keeps
    more directions.

    Args:
        X: The input matrix to be decomposed.
        eps: Relative energy threshold for truncation. Defaults to 1e-6.
        rmax: Maximum rank for the truncated SVD. Defaults to sys.maxsize.
        use_randomized: Allow the randomized-SVD path for small ``rmax``.
        rtol: If given, use the singular-value rule ``s_i >= rtol * s_0`` in place of
            the energy rule, and ignore ``eps``. Defaults to None (energy rule).

    Returns:
        U: Left singular vectors of the truncated SVD.
        s: Singular values of the truncated SVD.
        Vt: Right singular vectors (transposed) of the truncated SVD.
        lost_energy: The amount of energy lost due to truncation.
    """
    M, N = X.shape
    min_dim = min(M, N)
    use_randomized = use_randomized and rmax < 0.2 * min_dim and min_dim > 512
    # small rank approximation
    if use_randomized:
        U, s, V = torch.svd_lowrank(X, q=rmax, niter=5)
        Vt = V.T
    # tall-and-skinny
    elif M > 1.5 * N:
        Q, R = robust_qr(X)
        U_r, s, Vt = robust_svd(R)
        U = Q @ U_r
    # fat-and-short
    elif N > 1.5 * M:
        Q, R = robust_qr(X.T)
        U_r, s, Vt_r = robust_svd(R)
        U = Vt_r.T
        Vt = U_r.T @ Q.T
    # standard
    else:
        U, s, Vt = robust_svd(X)

    s_squared = s**2
    if rtol is not None:
        # singular-value rule: compare s_i against s_0 directly, no squaring, so the
        # resolvable floor is machine_eps rather than sqrt(machine_eps). See the docstring.
        rank_rel = int((s >= rtol * s[0]).sum().item())
    else:
        # energy calculation
        if use_randomized:
            # We only have the top singular values; so we compute the total energy from the original matrix.
            total_energy = (torch.norm(X) ** 2).item()
        else:
            total_energy = s_squared.sum().item()
        energies_at_each_rank = torch.cumsum(s_squared, dim=0)
        target_energy = (1.0 - eps**2) * total_energy

        # determine rank based on energy
        rank_rel = torch.searchsorted(energies_at_each_rank, target_energy, side="left").item() + 1
    rank = min(rank_rel, rmax)
    rank = max(rank, 1)  # ensure at least rank 1 is kept

    # calculate lost energy: sum of s^2 discarded values
    lost_energy = s_squared[rank:].sum().item() if rank < len(s) else 0.0
    return U[:, :rank], s[:rank], Vt[:rank, :], lost_energy


def robust_svd(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform a robust SVD on the input matrix X handling some torch non-fixed errors."""
    try:
        U, s, Vt = torch.linalg.svd(X, full_matrices=False)
    except Exception:
        try:
            # add gaussian noise for better stability
            U, s, Vt = torch.linalg.svd(X + 1e-12 * torch.randn_like(X), full_matrices=False)
        except Exception:
            # fallback to CPU SVD
            U, s, Vt = np.linalg.svd(X.cpu().numpy(), full_matrices=False)
            U, s, Vt = (
                torch.from_numpy(U),
                torch.from_numpy(s),
                torch.from_numpy(Vt),
            )
    return U, s, Vt


def robust_qr(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform a robust QR decomposition on the input matrix X handling some torch non-fixed errors."""
    if X.device.type == "cpu":
        # numpy is more stable for cpu
        Q, R = np.linalg.qr(X.cpu().numpy(), mode="reduced")
        Q, R = torch.from_numpy(Q), torch.from_numpy(R)
    else:
        Q, R = torch.linalg.qr(X, mode="reduced")
    return Q, R


def prrldu(
    M_in: torch.Tensor, eps: float = 0.0, rmax: int = -1, rmin: int = 1
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float,
]:
    """Computes the Partial Rank-Revealing LDU Decomposition with complete pivoting.

    As used for tensor cross interpolation in Núñez Fernández et al., SciPost Phys. 18, 104
    (2025), https://doi.org/10.21468/SciPostPhys.18.3.104.

    This algorithm decomposes a matrix such that P @ M @ Q ≈ L @ D @ U, where P and Q
    are permutation matrices applied to the rows and columns, respectively. The decomposition
    stops when the maximum element of the Schur complement falls below the `cutoff`, or when
    the rank boundaries (`rmin`, `rmax`) are reached.

    Args:
        M_in: The input matrix of shape (Nr, Nc) to be decomposed.
        cutoff: The tolerance threshold for rank determination.
            Maximum absolute values in the Schur complement below this are considered zero.
            Defaults to 0.0.
        rmax: The maximum allowed rank for the decomposition.
            If <= 0, it defaults to min(Nr, Nc). Defaults to -1.
        rmin: The minimum guaranteed rank for the decomposition,
            bypassing the cutoff condition until reached. Defaults to 1.

    Returns:
        - L: Lower triangular factor of shape (Nr, rank) with ones on the diagonal.
        - d: 1D tensor of shape (rank,) containing the diagonal pivots (D).
        - U: Upper triangular factor of shape (rank, Nc) with ones on the diagonal.
        - row_perm_inv: 1D tensor of inverse row permutation indices.
        - col_perm_inv: 1D tensor of inverse column permutation indices.
        - rps: 1D tensor of forward row permutation indices.
        - cps: 1D tensor of forward column permutation indices.
        - inf_error: The maximum absolute value of the remaining Schur complement
            at the point of truncation (infinity norm error measure).
    """
    device, dtype = M_in.device, M_in.dtype
    Nr, Nc = M_in.shape
    k = min(Nr, Nc)

    if rmax <= 0:
        rmax = k
    rmin = min(rmax, rmin)

    M = M_in.clone()

    # Track permutations natively as tensors
    rps = torch.arange(Nr, device=device)
    cps = torch.arange(Nc, device=device)

    # Pre-allocate L, d, U
    L = torch.eye(Nr, k, dtype=dtype, device=device)
    U = torch.eye(k, Nc, dtype=dtype, device=device)
    d = torch.zeros(k, dtype=dtype, device=device)

    inf_error = 0.0
    rank = 0

    for s in range(k):
        sub_M = M[s:, s:]
        if sub_M.numel() == 0:
            break

        # Complete pivoting
        Mabs = sub_M.abs()
        max_val = Mabs.max()

        # Rank-revealing stop conditions
        if rank >= rmin and (max_val < eps or rank >= rmax):
            inf_error = max_val.item()
            break

        if max_val == 0.0:
            break  # Matrix is exactly zero

        # Find the argmax in 2D
        flat_idx = Mabs.argmax().item()
        piv_row = (flat_idx // sub_M.shape[1]) + s
        piv_col = (flat_idx % sub_M.shape[1]) + s

        # Row swaps (M, rps, and previously computed parts of L)
        if piv_row != s:
            M[[s, piv_row], :] = M[[piv_row, s], :]
            rps[[s, piv_row]] = rps[[piv_row, s]]
            if s > 0:
                L[[s, piv_row], :s] = L[[piv_row, s], :s]

        # Column swaps (M, cps, and previously computed parts of U)
        if piv_col != s:
            M[:, [s, piv_col]] = M[:, [piv_col, s]]
            cps[[s, piv_col]] = cps[[piv_col, s]]
            if s > 0:
                U[:s, [s, piv_col]] = U[:s, [piv_col, s]]

        # Store pivot
        P = M[s, s]
        d[s] = P
        rank += 1

        # Store L and U multipliers independently based on their true dimensions
        if s < Nr - 1:
            L[(s + 1) :, s] = M[(s + 1) :, s] / P
        if s < Nc - 1:
            U[s, (s + 1) :] = M[s, (s + 1) :] / P

        if s < k - 1:
            # Schur complement update
            M[(s + 1) :, (s + 1) :] -= torch.outer(M[(s + 1) :, s], M[s, (s + 1) :] / P)

    # Truncate to revealed rank
    L = L[:, :rank]
    d = d[:rank]
    U = U[:rank, :]

    # Calculate inverse permutations efficiently using argsort
    row_perm_inv = torch.argsort(rps)
    col_perm_inv = torch.argsort(cps)

    return L, d, U, row_perm_inv, col_perm_inv, rps, cps, inf_error


def column_interpolative_prrldu(
    M: torch.Tensor, eps: float = 0.0, rmax: int = -1, rmin: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Computes the Interpolative Decomposition (ID) via Partial Rank-Revealing LDU.

    This factorizes the input matrix such that $M \\approx C Z$, where $C$ is a subset
    of the columns of $M$ (the skeleton matrix), and $Z$ is the interpolation matrix.
    The columns of $Z$ corresponding to the chosen skeleton columns form an identity matrix.

    Args:
        M: The input matrix of shape (Nr, Nc) to be decomposed.
        cutoff: The tolerance threshold for rank determination passed
            to the PRRLDU algorithm. Defaults to 0.0.
        rmax: The maximum allowed rank for the skeleton matrix.
            If <= 0, defaults to min(Nr, Nc). Defaults to -1.
        rmin: The minimum guaranteed rank for the skeleton matrix.
            Defaults to 1.

    Returns:
        - C: The skeleton matrix of shape (Nr, rank) containing the
            selected columns directly from M.
        - Z: The interpolation matrix of shape (rank, Nc).
        - skel_columns: 1D tensor of shape (rank,) containing the
            original column indices from M used to form C.
        - inf_error: The maximum absolute value of the remaining Schur complement
            from the PRRLDU step (infinity norm error measure).
    """
    _, d, U, _, col_perm_inv, _, cps, inf_error = prrldu(M, eps, rmax, rmin)
    rank = d.shape[0]

    # Extract relevant submatrices
    U11 = U[:, :rank]
    U12 = U[:, rank:]

    # Z12 = U11^{-1} @ U12
    Z12 = torch.linalg.solve_triangular(U11, U12, upper=True)

    Zp = torch.zeros((rank, M.shape[1]), dtype=M.dtype, device=M.device)
    Zp[:, :rank] = torch.eye(rank, dtype=M.dtype, device=M.device)
    Zp[:, rank:] = Z12

    # Finalize interpolation and skeleton matrices
    skel_columns = cps[:rank]
    Z = Zp[:, col_perm_inv]
    C = M[:, skel_columns]

    return C, Z, skel_columns, inf_error


