"""Tensor cross interpolation (TCI) of the Hadamard product of several TTs, with maxvol pivots
and a partially rank-revealing LDU (prrLDU) for the interpolation step.
If you use this method, please cite the original paper(s).

References:
  - I. Oseledets, E. Tyrtyshnikov. TT-cross approximation for multidimensional arrays.
    Linear Algebra Appl. 432(1), 2010. https://doi.org/10.1016/j.laa.2009.07.024
  - Y. Núñez Fernández et al. Learning tensor networks with tensor cross interpolation: new
    algorithms and libraries. SciPost Phys. 18, 104, 2025. https://doi.org/10.21468/SciPostPhys.18.3.104
  - S. A. Goreinov, I. V. Oseledets, D. V. Savostyanov, E. E. Tyrtyshnikov, N. L. Zamarashkin.
    How to find a good submatrix. In Matrix Methods: Theory, Algorithms and Applications, 2010.
    https://doi.org/10.1142/9789812836021_0015
"""

from __future__ import annotations

import logging
from functools import reduce
from operator import mul
from typing import Callable, Literal

import numpy as np
import torch
from einops import rearrange
from tqdm import tqdm

from symtt.base import TT
from symtt.maxvol import right_envs_tts_maxvol
from symtt.linalg import column_interpolative_prrldu as prrLDU
from symtt.contract import contract

logger = logging.getLogger(__name__)


def tci(
    tts: list[TT],
    rmax: int = 1024,
    eps: float = 1e-6,
    num_sweeps: int = 2,
    open_sites: int = 2,
    maxvol_selection: Literal["maxvol", "QR"] = "maxvol",
    skip_orthogonalization: bool = False,
    stabilize_maxvol: bool = True,
    extract_sweep_scale: bool = True,
    compute_device: torch.device | None = None,
    verbose: bool = True,
) -> TT:
    storage_device = tts[0].device
    compute_device = compute_device if compute_device is not None else storage_device
    tts = [
        tt.to(compute_device).orthogonalize(direction="right")[0].to(storage_device) for tt in tts
    ]
    d = len(tts[0].cores)
    K = len(tts)
    dtype = tts[0].dtype
    # Warm-up right envs with maxvol sweep
    right_envs, _ = right_envs_tts_maxvol(
        tts,
        op="hadamard",
        rmax=rmax,
        until_core=1,
        skip_orthogonalization=True,
        stabilize=stabilize_maxvol,
        selection=maxvol_selection,
        compute_device=compute_device,
        verbose=verbose,
    )  # (K, d) envs. right_envs[k][i] is the env for tt k starting from the right of i
    left_envs = [
        [torch.tensor([float("nan")]) for _ in range(d)] for _ in tts
    ]  # (K, d) envs. placeholder until they are filled
    for k in range(K):
        left_envs[k][0] = torch.ones((1, 1), device=storage_device, dtype=dtype)
    assert num_sweeps >= 1, "num_sweeps must be at least 1"
    res_cores: list[torch.Tensor] = []
    for sweep in range(num_sweeps):
        res_cores, left_envs = L2R_TCI(
            tts,
            left_envs,
            right_envs,
            rmax,
            op="hadamard",
            open_sites=open_sites,
            eps=eps,
            extract_scale=extract_sweep_scale,
            verbose=verbose,
            sweep_desc=f"Sweep {sweep + 1}/{num_sweeps} (L2R)",
            compute_device=compute_device,
        )
        res_cores, right_envs = R2L_TCI(
            tts,
            left_envs,
            right_envs,
            rmax,
            op="hadamard",
            open_sites=open_sites,
            eps=eps,
            extract_scale=extract_sweep_scale,
            verbose=verbose,
            sweep_desc=f"Sweep {sweep + 1}/{num_sweeps} (R2L)",
            compute_device=compute_device,
        )
    assert len(res_cores) == d, f"Expected {d} cores, got {len(res_cores)}"
    return TT(res_cores)


def L2R_TCI(
    tts: list[TT],
    left_envs: list[list[torch.Tensor]],
    right_envs: list[list[torch.Tensor]],
    rmax: int,
    op: Literal["hadamard"] | Callable[[list[torch.Tensor]], torch.Tensor] = "hadamard",
    open_sites: int = 2,
    eps: float = 1e-6,
    extract_scale: bool = True,
    verbose: bool = False,
    sweep_desc: str = "L2R TCI Sweep",
    compute_device: torch.device | None = None,
) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
    """Forward sweep (left to right) of TCI. Returns the new cores and the updated left envs."""
    left_envs = left_envs.copy()
    d = len(tts[0].cores)
    storage_device = tts[0].device
    compute_device = compute_device if compute_device is not None else storage_device
    physical_dims = tts[0].dims
    res_cores: list[torch.Tensor] = []
    if op == "hadamard":
        op = lambda approx_list: reduce(mul, approx_list)
    elif callable(op):
        op = op
    else:
        raise ValueError(f"Unsupported op: {op}")
    for i in tqdm(range(d - 1), desc=sweep_desc, disable=not verbose):
        residual_size = np.prod(physical_dims[i:], dtype=float)
        if residual_size > rmax:
            contract_exactly_until = min(i + open_sites, d)  # not included
        else:
            contract_exactly_until = d
        all_physical_approx: list[torch.Tensor] = []
        for k, tt in enumerate(tts):
            L = left_envs[k][i].to(compute_device)
            C = tt.cores[i].to(compute_device)
            for j in range(i + 1, contract_exactly_until):
                C = contract(
                    "rL ... bond, bond n rR -> rL ... n rR",
                    C,
                    tt.cores[j].to(compute_device),
                    slice_over=["n", "rL"],
                    chunk_size=[1, 32],
                )
            physical_approx = contract(
                "pL rL, rL ... rR -> pL ... rR", L, C, slice_over=["pL"], chunk_size=32
            )
            if contract_exactly_until < d:
                R = right_envs[k][contract_exactly_until - 1].to(compute_device)
                physical_approx = contract(
                    "pL ... rR, rR pR -> pL ... pR",
                    physical_approx,
                    R,
                    slice_over=["pL"],
                    chunk_size=32,
                )
            all_physical_approx.append(physical_approx)
        # Op + Interpolative Decomposition
        if extract_scale:
            # Scale each factor to prevent overflow in the Hadamard product.
            # Zt and pivot are invariant to scaling, so this only affect Ct.
            # We recover correct absolute values for the boundary core from unscaled slices.
            all_scaled_approx = [
                approx / approx.abs().max().clamp(min=1e-30) for approx in all_physical_approx
            ]
            op_approx = op(all_scaled_approx)
            op_approx = rearrange(op_approx, "pL n ... pR -> (pL n) (... pR)")
            local_eps = eps
            Ct, Zt, pivot, _ = prrLDU(op_approx.T, eps=local_eps, rmax=rmax)
        else:
            op_approx = op(all_physical_approx)
            op_approx = rearrange(op_approx, "pL n ... pR -> (pL n) (... pR)")
            Ct, Zt, pivot, _ = prrLDU(op_approx.T, eps=eps, rmax=rmax)
        res_cores.append(
            rearrange(Zt.T, "(pL n) rnew -> pL n rnew", n=physical_dims[i]).to(storage_device)
        )
        if i == d - 2:
            if extract_scale:
                # Recompute last core from unscaled slices to preserve correct magnitude
                unscaled_slices = [
                    rearrange(approx, "pL n ... pR -> (pL n) (... pR)")[pivot, :]
                    for approx in all_physical_approx
                ]
                last_core_flat = op(unscaled_slices)
                last_core = rearrange(last_core_flat, "rnew (n_last one) -> rnew n_last one", one=1)
            else:
                last_core = rearrange(Ct.T, "rnew (n_last one) -> rnew n_last one", one=1)
            res_cores.append(last_core.to(storage_device))

        # Re-interpolate left environments
        for k, tt in enumerate(tts):
            L = left_envs[k][i].to(compute_device)
            C = tt.cores[i].to(compute_device)
            contracted = contract("pL rL, rL n rR -> pL n rR", L, C, slice_over=["n"], chunk_size=1)
            contracted_flat = rearrange(contracted, "pL n rR -> (pL n) rR")
            left_envs[k][i + 1] = contracted_flat[pivot, :].to(storage_device)
    return res_cores, left_envs


def R2L_TCI(
    tts: list[TT],
    left_envs: list[list[torch.Tensor]],
    right_envs: list[list[torch.Tensor]],
    rmax: int,
    op: Literal["hadamard"] | Callable[[list[torch.Tensor]], torch.Tensor] = "hadamard",
    open_sites: int = 2,
    eps: float = 1e-6,
    extract_scale: bool = True,
    verbose: bool = False,
    sweep_desc: str = "R2L TCI Sweep",
    compute_device: torch.device | None = None,
) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
    """Backward sweep (right to left) of TCI. Returns the new cores and the updated right envs."""
    right_envs = right_envs.copy()
    d = len(tts[0].cores)
    storage_device = tts[0].device
    compute_device = compute_device if compute_device is not None else storage_device
    physical_dims = tts[0].dims
    res_cores: list[torch.Tensor] = []
    if op == "hadamard":
        op = lambda approx_list: reduce(mul, approx_list)
    elif callable(op):
        op = op
    else:
        raise ValueError(f"Unsupported op: {op}")
    for i in tqdm(reversed(range(1, d)), desc=sweep_desc, disable=not verbose):
        residual_size = np.prod(physical_dims[: i + 1], dtype=float)
        if residual_size > rmax:
            contract_exactly_until = max(i - open_sites, -1)  # not included
        else:
            contract_exactly_until = -1
        all_physical_approx: list[torch.Tensor] = []
        for k, tt in enumerate(tts):
            R = right_envs[k][i].to(compute_device)
            C = tt.cores[i].to(compute_device)
            for j in reversed(range(contract_exactly_until + 1, i)):
                C = contract(
                    "rL n bond, bond ... rR -> rL n ... rR",
                    tt.cores[j].to(compute_device),
                    C,
                    slice_over=["n", "rR"],
                    chunk_size=[1, 32],
                )
            physical_approx = contract(
                "rL ... rR, rR pR -> rL ... pR", C, R, slice_over=["pR"], chunk_size=32
            )
            if contract_exactly_until >= 0:
                L = left_envs[k][contract_exactly_until + 1].to(compute_device)
                physical_approx = contract(
                    "pL rL, rL ... rR -> pL ... rR",
                    L,
                    physical_approx,
                    slice_over=["pL"],
                    chunk_size=32,
                )
            all_physical_approx.append(physical_approx)
        # Op + Interpolative Decomposition
        if extract_scale:
            all_scaled_approx = [
                approx / approx.abs().max().clamp(min=1e-30) for approx in all_physical_approx
            ]
            op_approx = op(all_scaled_approx)
            op_approx = rearrange(op_approx, "pL ... n pR -> (pL ...) (n pR)")
            local_eps = eps
            Ct, Zt, pivot, _ = prrLDU(op_approx, eps=local_eps, rmax=rmax)
        else:
            op_approx = op(all_physical_approx)
            op_approx = rearrange(op_approx, "pL ... n pR -> (pL ...) (n pR)")
            Ct, Zt, pivot, _ = prrLDU(op_approx, eps=eps, rmax=rmax)
        res_cores.insert(
            0, rearrange(Zt, "rnew (n pR) -> rnew n pR", n=physical_dims[i]).to(storage_device)
        )
        if i == 1:
            if extract_scale:
                # Recompute first core from unscaled slices to preserve correct magnitude
                unscaled_slices = [
                    rearrange(approx, "pL ... n pR -> (pL ...) (n pR)")[:, pivot]
                    for approx in all_physical_approx
                ]
                first_core_flat = op(unscaled_slices)
                first_core = rearrange(
                    first_core_flat, "(one n_first) rnew -> one n_first rnew", one=1
                )
            else:
                first_core = rearrange(Ct, "(one n_first) rnew -> one n_first rnew", one=1)
            res_cores.insert(0, first_core.to(storage_device))
        # Re-interpolate right environments
        for k, tt in enumerate(tts):
            C = tt.cores[i].to(compute_device)
            R = right_envs[k][i].to(compute_device)
            contracted = contract("rL n rR, rR pR -> rL n pR", C, R, slice_over=["n"], chunk_size=1)
            contracted_flat = rearrange(contracted, "rL n pR -> rL (n pR)")
            right_envs[k][i - 1] = contracted_flat[:, pivot].to(storage_device)
    return res_cores, right_envs
