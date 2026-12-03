"""Maximum-volume row selection (maxvol, rectangular maxvol) and maxvol-based right environments.

``maxvol`` and ``maxvol_rect`` are PyTorch ports of the implementations in teneva
(https://github.com/AndreiChertkov/teneva, MIT License,
Copyright (C) 2020-2024 Andrei Chertkov, Gleb Ryzhakov, Ivan Oseledets).
If you use this method, please cite the original paper(s).

References:
  - S. A. Goreinov, I. V. Oseledets, D. V. Savostyanov, E. E. Tyrtyshnikov, N. L. Zamarashkin.
    How to find a good submatrix. In Matrix Methods: Theory, Algorithms and Applications, 2010.
    https://doi.org/10.1142/9789812836021_0015
  - A. Mikhalev, I. V. Oseledets. Rectangular maximum-volume submatrices and their
    applications. Linear Algebra Appl. 538, 2018. https://arxiv.org/abs/1502.07838
"""

from __future__ import annotations

from functools import reduce
from operator import add, mul
from typing import Literal

import torch
from einops import rearrange, repeat
from scipy.linalg import qr as scipy_qr

from tqdm import tqdm

from symtt.base import TT
from symtt.linalg import truncated_svd
from symtt.contract import contract


def right_envs_tts_maxvol(
    tts: list[TT],
    op: Literal["hadamard", "sum"] = "hadamard",
    rmax: int = 1024,
    until_core: int = 1,
    selection: Literal["maxvol", "QR"] = "maxvol",
    skip_orthogonalization: bool = False,
    stabilize: bool = False,
    compute_device: torch.device | None = None,
    verbose: bool = False,
) -> tuple[list[list[torch.Tensor]], torch.Tensor]:
    """Compute the right environments of a list of TTs joined by an elementwise operation, using MaxVol to select the most important paths."""
    storage_device = tts[0].device
    compute_device = compute_device if compute_device is not None else storage_device
    dtype = tts[0].dtype
    d = len(tts[0].cores)
    K = len(tts)
    right_envs = [[torch.ones((1, 1), device=storage_device, dtype=dtype)] for _ in tts]
    paths = torch.empty((1, 0), device=compute_device, dtype=torch.long)
    if not skip_orthogonalization:
        tts_orth = []
        for tt in tts:
            tt_gpu = tt.to(compute_device)
            tt_orth = tt_gpu.orthogonalize(direction="right", distribute_scale=True)[0]
            tts_orth.append(tt_orth.to(storage_device))
        tts = tts_orth
        del tts_orth
    for i in tqdm(
        reversed(range(until_core, d)), desc="RtoL MaxVol Environments", disable=not verbose
    ):
        currents_flat = []
        for k, tt in enumerate(tts):
            core = tt.cores[i].to(compute_device)
            prev = right_envs[k][0].to(compute_device)
            current = contract("rL n rR, rR p -> rL n p", core, prev)
            current_flat = rearrange(current, "rL n p -> rL (n p)")
            currents_flat.append(current_flat)
        if stabilize:
            global_scale = max(cf.abs().max() for cf in currents_flat)
            if global_scale > 0:
                currents_flat = [cf / global_scale for cf in currents_flat]
        if i > 0:
            if op == "hadamard":
                # rL_0 np, ..., rL_K np -> rL_0 ... rL_K np
                eq = ",".join([f"rL_{k} np" for k in range(K)])
                eq += f"-> {' '.join([f'rL_{k}' for k in range(K)])} np"
                combined = contract(eq, *currents_flat)
                combined = rearrange(combined, "... np -> (...) np")  # (rL_1 * ... * rL_K, n p)
            elif op == "sum":
                combined = torch.cat(currents_flat, dim=0)  # (rL_1 + ... + rL_K, n p)
            else:
                raise ValueError(f"Invalid operation: {op}")
            if selection == "maxvol":
                best_cols = maxvol_pivots(combined.T, rmax=rmax)
            elif selection == "QR":
                best_cols = maxvol_pivots_QRsurrogate(combined.T, rmax=rmax)
            else:
                raise ValueError(f"Invalid selection method: {selection}")
            assert len(best_cols) <= rmax, (
                f"Selected more columns than rmax: {len(best_cols)} > {rmax}"
            )
        else:
            assert all(cf.shape[0] == 1 for cf in currents_flat), (
                "First cores should have left rank 1"
            )
            if op == "hadamard":
                combined = reduce(mul, currents_flat)  # (1, n p)
            elif op == "sum":
                combined = reduce(add, currents_flat)  # (1, n p)
            else:
                raise ValueError(f"Invalid operation: {op}")
            best_cols = torch.argmax(combined.squeeze(0).abs()).unsqueeze(0)  # shape (1,)
        if i != 0:
            for k in range(K):
                right_envs[k].insert(0, currents_flat[k][:, best_cols].to(storage_device))
        # Update paths
        P = paths.shape[0]  # number of previous pivots
        N = tts[0].cores[i].shape[1]  # physical dim at this core
        repeated_paths = repeat(paths, "p length -> (n p) length", n=N)
        new_indices = repeat(torch.arange(N, device=compute_device), "n -> (n p) 1", p=P)
        paths = torch.cat([new_indices, repeated_paths], dim=1)[best_cols, :]
    best_path = paths[0, :]  # shape(d,)
    for i in reversed(range(until_core)):
        if i != 0:
            for k in range(K):
                right_envs[k].insert(
                    0, torch.tensor([float("nan")])
                )  # placeholder for first env, never used
        best_path = torch.cat(
            [torch.tensor([-1], device=compute_device), best_path], dim=0
        )  # add dummy index
    assert all(len(envs) == d for envs in right_envs), (
        f"Expected {d} right environments, got {[len(envs) for envs in right_envs]}"
    )
    assert best_path.shape[0] == d, f"Expected best path of length {d}, got {best_path.shape[0]}"
    return right_envs, best_path


def maxvol_pivots_QRsurrogate(matrix: torch.Tensor, rmax: int) -> torch.Tensor:
    """
    Finds the most linearly independent/highest volume rows of a matrix using a QR-based surrogate.
    Args:
        matrix: (candidates, features)
        rmax: maximum number of rows to select
    Returns:
        indices of the selected rows, shape (min(rmax, candidates),)
    """
    A = matrix.detach().cpu().numpy()  # (candidates, features)

    # QRCP selects columns, so transpose: columns of A.T = rows of A. The pivot order ranks
    # all rows (most independent first), so it can return more rows than A has columns,
    # like `maxvol_pivots` does.
    _, _, P = scipy_qr(A.T, mode="economic", pivoting=True)
    k = min(rmax, A.shape[0])

    return torch.tensor(P[:k], device=matrix.device, dtype=torch.long)


def maxvol_pivots(A: torch.Tensor, rmax: int) -> torch.Tensor:
    """
    Finds the most linearly independent/highest volume rows of a matrix using the proper MaxVol algorithm.
    Args:
        A: matrix of shape (candidates, features). candidates > r for maxvol to be meaningful.
            If candidates <= r, all rows are returned.
        rmax: maximum number of rows to select
    Returns:
        indices of the selected rows, shape (min(rmax, candidates),)
    """
    n, r = A.shape
    if n <= rmax:
        # Fewer candidates than features: just return all of them
        return torch.arange(n, device=A.device, dtype=torch.long)
    max_rows = min(rmax, n)
    if max_rows < r:
        _, _, Vt, _ = truncated_svd(A, rmax=max_rows)
        A = A @ Vt.T  # (n, max_rows)
        r = max_rows
    if max_rows == r:
        indices, _ = maxvol(A)
    else:
        # Rectangular maxvol: up to rmax rows, r ≤ rmax ≤ n
        max_new_rows = max_rows - r
        assert max_new_rows >= 0, "max_rows must be greater than the number of features (r)"
        indices, _ = maxvol_rect(A, dr_max=max_new_rows)

    return indices


def maxvol(A, e=1.05, k=100):
    """Compute the maximal-volume submatrix for given tall matrix.

    Args:
        A (torch.Tensor): tall matrix of shape [n, r] (n > r).
            For best precision, use dtype=torch.float64.
        e (float): accuracy parameter (should be >= 1).
        k (int): maximum number of iterations (should be >= 1).

    Returns:
        (torch.Tensor, torch.Tensor): row indices I of shape [r] (int64) and
        coefficient matrix B of shape [n, r], such that A ≈ B @ A[I, :].
    """
    n, r = A.shape

    if n <= r:
        raise ValueError('Input matrix should be "tall"')

    # --- LU decomposition to find initial pivot rows ---
    # torch.linalg.lu returns (P, L, U) where P is a permutation matrix,
    # matching scipy.linalg.lu(A) with permute_l=False.
    P, L, U = torch.linalg.lu(A)

    # Initial row indices: for each of the r columns of P[:, :r],
    # pick the row with the largest entry (the permutation's assignment).
    I = P[:, :r].argmax(dim=0)

    # B = A @ inv(A[I]) with A[I] = L[:r] @ U, computed as B^T = L[:r]^{-T} U^{-T} A^T
    # (teneva: two solve_triangular calls with trans=1).
    # Solve U^T Q = A^T (U^T is lower triangular)  =>  Q = U^{-T} A^T
    Q = torch.linalg.solve_triangular(U.T, A.T, upper=False, left=True, unitriangular=False)
    # Solve L[:r, :]^T B^T = Q (L[:r]^T is unit upper triangular)  =>  B^T = L[:r]^{-T} Q
    B = torch.linalg.solve_triangular(L[:r, :].T, Q, upper=True, left=True, unitriangular=True).T

    # --- Iterative refinement ---
    for _ in range(k):
        abs_B = B.abs()
        idx = abs_B.argmax()
        i = idx // r
        j = idx % r

        if abs_B[i, j] <= e:
            break

        I[j] = i

        bj = B[:, j].clone()
        bi = B[i, :].clone()
        bi[j] -= 1.0

        B -= torch.outer(bj, bi / B[i, j])

    return I, B


def maxvol_rect(A, e=1.1, dr_min=0, dr_max=None, e0=1.05, k0=10):
    """Compute the maximal-volume rectangular submatrix for given tall matrix.

    Args:
        A (torch.Tensor): tall matrix of shape [n, r] (n > r).
            For best precision, use dtype=torch.float64.
        e (float): accuracy parameter.
        dr_min (int): minimum number of added rows (>= 0, <= n-r).
        dr_max (int): maximum number of added rows (>= 0, or None).
        e0 (float): accuracy parameter for the inner maxvol call.
        k0 (int): maximum number of iterations for the inner maxvol call.

    Returns:
        (torch.Tensor, torch.Tensor): row indices I of shape [r + dr] and
        coefficient matrix B of shape [n, r + dr].
    """
    n, r = A.shape
    r_min = r + dr_min
    r_max = r + dr_max if dr_max is not None else n
    r_max = min(r_max, n)

    if r_min < r or r_min > r_max or r_max > n:
        raise ValueError("Invalid minimum/maximum number of added rows")

    I0, B = maxvol(A, e0, k0)

    I = torch.zeros(r_max, dtype=torch.int64, device=A.device)
    I[:r] = I0
    S = torch.ones(n, dtype=A.dtype, device=A.device)
    S[I0] = 0.0
    F = S * torch.linalg.norm(B, dim=1) ** 2

    for ki in range(r, r_max):
        i = F.argmax()

        if ki >= r_min and F[i] <= e * e:
            break

        I[ki] = i
        S[i] = 0.0

        v = B @ B[i]
        l = 1.0 / (1.0 + v[i])
        B = torch.cat([B - l * torch.outer(v, B[i]), (l * v).unsqueeze(1)], dim=1)
        F = S * (F - l * v * v)

    I = I[: B.shape[1]]
    B[I] = torch.eye(B.shape[1], dtype=B.dtype, device=B.device)

    return I, B
