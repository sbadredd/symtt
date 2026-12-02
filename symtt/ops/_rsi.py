from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import torch

# from rsi import HadamardTT_RSI_fs
from tqdm import tqdm

from symtt.base import TT
from symtt.sketch import (
    one_cluster_basis_sketch,
    random_TT,
    right_envs_KRPsketch,
    right_envs_TTsketch,
)

from ._tci import L2R_TCI, R2L_TCI

logger = logging.getLogger(__name__)


# def rsi_thirdparty(
#     tts: list[TT],
#     open_sites: int = 2,
#     rmax: int = 1024,
#     eps: float = 0.0,
#     oversample: int = 50,
#     seed: int = 0,
#     **kwargs,
# ) -> TT:
#     """RSI routine

#     Args:
#         tts: List of TT tensors to be multiplied element-wise.
#         open_sites: Number of indices to be open (unsketched).
#         rmax: Maximum bond dimension of output TT.
#         eps: Tolerance for truncation. 0 = use rmax only.
#         oversample: Oversampling parameter for sketching.
#         seed: Random seed for reproducibility.
#     """
#     numpy_tt_cores = [[c.cpu().numpy() for c in tt.cores] for tt in tts]
#     physical_dim = min([core.shape[1] for core in tts[0].cores])
#     sketch_dim = int(np.ceil(rmax / physical_dim)) + oversample
#     tt_g, ranks_g, interp_sets = HadamardTT_RSI_fs(
#         numpy_tt_cores,
#         contract_core_number=open_sites,
#         max_rank=rmax,
#         eps=eps,
#         sketch_dim=sketch_dim,
#         seed=seed,
#     )
#     return TT(
#         [
#             torch.from_numpy(core).to(tts[0].cores[0].dtype).to(tts[0].cores[0].device)
#             for core in tt_g
#         ]
#     )


def rsi(
    tts: list[TT],
    rmax: int = 1024,
    eps: float = 1e-6,
    oversample: int = 50,
    open_sites: int = 2,
    num_sweeps: int = 2,
    sketch_type: Literal["KRP", "TT"] = "KRP",
    noise_type: Literal["gaussian", "rademacher"] = "gaussian",
    normalize_compression: bool = True,
    extract_sweep_scale: bool = True,
    compute_device: torch.device | None = None,
    verbose: bool = True,
) -> TT:
    """RSI routine

    Args:
        tts: List of TT tensors to be multiplied element-wise.
        rmax: Maximum bond dimension of output TT.
        eps: Tolerance for truncation. 0 = use rmax only.
        oversample: Oversampling parameter for sketching.
        open_sites: Number of indices to be open (unsketched).
        seed: Random seed for reproducibility.
        noise_type: Type of noise to use for sketching.
        normalize_compression: Whether to normalize the compressed tensors along the sketch dim.
    """
    if not all(isinstance(tt, TT) for tt in tts):
        raise ValueError("All inputs must be TT instances.")
    if len(tts) < 2:
        raise ValueError("At least two TT tensors are required for Hadamard product.")
    if not all(tt.compatible(tts[0]) for tt in tts):
        raise ValueError("All TT tensors must have the same physical shape for Hadamard product.")
    physical_dims = [core.shape[1] for core in tts[0].cores]
    d = len(physical_dims)
    storage_device = tts[0].device
    compute_device = compute_device if compute_device is not None else storage_device
    dtype = tts[0].cores[0].dtype
    tts = [
        tt.to(compute_device).orthogonalize(direction="right")[0].to(storage_device) for tt in tts
    ]
    # Prepare sketch matrices for Step 1
    sketch_dim = int(np.ceil(rmax / min(physical_dims))) + oversample
    right_envs: list[list[torch.Tensor]] = []
    if sketch_type == "KRP":
        sketches = one_cluster_basis_sketch(
            physical_dims, sketch_dim, noise_type, device=storage_device, dtype=dtype
        )
        for tt in tqdm(tts, desc="Caching sketch compressions (KRP)", disable=not verbose):
            right_envs.append(
                right_envs_KRPsketch(
                    tt.cores,
                    sketches,
                    open_sites,
                    normalize=normalize_compression,
                    compute_device=compute_device,
                )
            )
    elif sketch_type == "TT":
        sketches = random_TT(
            physical_dims, sketch_dim, noise_type, device=storage_device, dtype=dtype
        )
        for tt in tqdm(tts, desc="Caching sketch compressions (TT)", disable=not verbose):
            right_envs.append(
                right_envs_TTsketch(
                    tt.cores,
                    sketches,
                    open_sites,
                    normalize=normalize_compression,
                    compute_device=compute_device,
                )
            )
    else:
        raise ValueError(f"Unsupported sketching method: {sketch_type}")

    left_envs = [
        [torch.tensor([float("nan")]) for _ in range(d)] for _ in tts
    ]  # (K, d) envs. placeholder until they are filled
    for k in range(len(tts)):
        left_envs[k][0] = torch.ones((1, 1), device=storage_device, dtype=dtype)
    # TCI
    res_cores: list[torch.Tensor] = []
    if num_sweeps < 1:
        num_sweeps = 1
        do_only_l2r = True
    else:
        do_only_l2r = False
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
        if do_only_l2r:
            break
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
    assert len(res_cores) == d, f"Expected {d} cores in result, got {len(res_cores)}"
    return TT(res_cores)
