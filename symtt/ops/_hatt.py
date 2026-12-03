"""HaTT: randomized recompression of a Hadamard product of two TTs, sketching the product
without ever forming it.
If you use this method, please cite the original paper(s).

References:
  - Z. Sun, J. Huang, C. Xiao, C. Yang. HaTT: Hadamard avoiding TT recompression. 2024.
    https://arxiv.org/abs/2410.04385
  - H. Al Daas, G. Ballard, P. Cazeaux, E. Hallman, A. Miedlar, M. Pasha, T. W. Reid,
    A. K. Saibaba. Randomized algorithms for rounding in the Tensor-Train format. 2021.
    https://arxiv.org/abs/2110.04393
"""

from __future__ import annotations

import logging
from typing import Literal

import torch
from einops import rearrange
from tqdm import tqdm

from symtt.base import TT
from symtt.sketch import (
    one_cluster_basis_sketch,
    random_TT,
    right_envs_KRPsketch_on_hadamard,
    right_envs_TTsketch_on_hadamard,
)
from symtt.linalg import truncated_svd
from symtt.contract import contract

logger = logging.getLogger(__name__)


def hatt_iterative(
    a: TT,
    b: TT,
    nswp: int = 2,
    rmax: int = 1024,
    eps: float = 1e-10,
    oversample: int = 10,
    verbose: bool = False,
    compute_device: torch.device | None = None,
    **kwargs,
) -> TT:
    res = hatt(
        a,
        b,
        rmax=rmax,
        eps=eps,
        oversample=oversample,
        verbose=verbose,
        compute_device=compute_device,
        **kwargs,
    )
    if nswp > 1 and "sketch_type" in kwargs and kwargs["sketch_type"] != "TT":
        logger.warning(
            "Iterative refinement with nswp > 1 is only implemented for TT sketch. Ignoring nswp."
        )
        return res
    for _ in range(nswp - 1):
        res = hatt(
            a,
            b,
            initial_guess=res,
            rmax=rmax,
            eps=eps,
            oversample=oversample,
            verbose=verbose,
            compute_device=compute_device,
            **kwargs,
        )
    return res


def hatt(
    a: TT,
    b: TT,
    initial_guess: TT | None = None,
    rmax: int = 1024,
    eps: float = 1e-10,
    oversample: int = 20,
    sketch_type: Literal["KRP", "TT"] = "TT",
    noise_type: Literal["gaussian", "rademacher"] = "rademacher",
    orthogonalize_sketch: bool = True,
    normalize_compression: bool = True,
    compute_device: torch.device | None = None,
    verbose: bool = False,
) -> TT:
    if not (isinstance(a, TT) and isinstance(b, TT)):
        raise ValueError("Inputs must be TT instances.")
    if not a.compatible(b):
        raise ValueError("Dimension mismatch: tensors must have the same full shape for hadamard.")
    dims = a.dims
    d = len(dims)
    storage_device = a.device
    compute_device = compute_device if compute_device is not None else storage_device
    a = a.to(compute_device).orthogonalize(direction="right")[0].to(storage_device)
    b = b.to(compute_device).orthogonalize(direction="right")[0].to(storage_device)
    dtype = a.cores[0].dtype
    sketch_dim = rmax + oversample
    if sketch_type == "TT":
        if initial_guess is not None:
            sketches = initial_guess.cores
        else:
            sketches = random_TT(
                dims,
                sketch_dim,
                noise_type=noise_type,
                device=storage_device,
                dtype=dtype,
                orthogonalize_sketch=orthogonalize_sketch,
            )
        right_envs = right_envs_TTsketch_on_hadamard(
            a.cores,
            b.cores,
            sketches,
            until_core=1,
            normalize=normalize_compression,
            compute_device=compute_device,
        )
    elif sketch_type == "KRP":
        if initial_guess is not None:
            logger.warning("Initial guess is not supported for KRP sketch. Ignoring it.")
        sketches = one_cluster_basis_sketch(
            dims, sketch_dim=sketch_dim, noise_type=noise_type, device=storage_device, dtype=dtype
        )
        right_envs = right_envs_KRPsketch_on_hadamard(
            a.cores,
            b.cores,
            sketches,
            until_core=1,
            normalize=normalize_compression,
            compute_device=compute_device,
        )
    else:
        raise ValueError(f"Unsupported sketch type: {sketch_type}")
    # Left-to-right projection
    res_cores = []
    Left = torch.eye(1, device=compute_device, dtype=dtype)
    for k in tqdm(range(d), desc="Hadamard L-to-R Projection", disable=not verbose):
        # We approximate the result matrix M formed by
        # (i) its valid environment from the left,
        # (ii) the current cores core_a \otimes core_b,
        # (iii) the sketched environment of the right, previously sketched,
        # such that M = Left^T @ (core_a \otimes core_b) @ Right
        core_a = a.cores[k].to(compute_device)
        core_b = b.cores[k].to(compute_device)
        if k == d - 1:
            Right = torch.eye(1, device=compute_device, dtype=dtype)  # dummy for the last core
        else:
            Right = right_envs[k].to(compute_device)  # (ra_out * rb_out, rom_out)
        Left = rearrange(
            Left,
            "rprev (ra_in rb_in) -> rprev ra_in rb_in",
            ra_in=core_a.shape[0],
            rb_in=core_b.shape[0],
        )
        # Compute M = Left^T @ (core_a \otimes core_b) @ Right.
        # Matrix-Kronecker properties allow us to do this efficiently without ever materializing
        # the huge intermediate (core_a \otimes core_b) tensor. opt_einsum optimizes this.
        Right = rearrange(
            Right, "(ra_out rb_out) rom_out -> ra_out rb_out rom_out", ra_out=core_a.shape[2]
        )
        M = contract(
            "rprev ra_in rb_in, ra_in n ra_out, rb_in n rb_out, ra_out rb_out rom_out"
            " -> rprev n rom_out",
            Left,
            core_a,
            core_b,
            Right,
            slice_over=["n"],
        )
        if k == d - 1:
            # last core, rom_out is 1, so we can skip the SVD
            res_cores.append(M.to(storage_device))
            break
        M = rearrange(M, "rprev n rom_out -> (rprev n) rom_out")
        # We want to find the best rank-rmax approximation of M, which will be our new core.
        U_hat, _, _, _ = truncated_svd(M, eps=eps, rmax=rmax, use_randomized=False)
        new_core = rearrange(U_hat, "(rprev n) rnew -> rprev n rnew", n=dims[k])
        res_cores.append(new_core.to(storage_device))
        # Update Left for the next iteration
        # Note: here we are recomputing Left^T @ (core_a \otimes core_b) a second time. It appears
        # as an intermediate result in the contraction that gives M. But this is on purpose; it's
        # better to avoid materializing this term due to its high memory cost.
        Left = contract(
            "rprev n rnew, rprev ra_in rb_in, ra_in n ra_out, rb_in n rb_out -> rnew ra_out rb_out",
            new_core,
            Left,
            core_a,
            core_b,
            slice_over=["rnew"],
            chunk_size=32,
        )
        Left = rearrange(Left, "rnew ra_out rb_out -> rnew (ra_out rb_out)")
        del M, U_hat, Right  # free GPU memory
    return TT(res_cores)
