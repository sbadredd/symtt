"""Random sketches of tensor trains: Khatri-Rao product (KRP) and TT sketches, and their
right environments.
If you use this method, please cite the original paper(s).

References:
  - H. Al Daas, G. Ballard, P. Cazeaux, E. Hallman, A. Miedlar, M. Pasha, T. W. Reid,
    A. K. Saibaba. Randomized algorithms for rounding in the Tensor-Train format. 2021.
    https://arxiv.org/abs/2110.04393
"""

from __future__ import annotations

from typing import Literal

import torch
from einops import rearrange

from symtt.base import TT
from symtt.contract import contract


def one_cluster_basis_sketch(
    physical_dims: list[int],
    sketch_dim: int,
    noise_type: Literal["gaussian", "rademacher", "one_hot"] = "gaussian",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """Generate sketch matrices for the KRP-style sketch.

    Returns:
        list[torch.Tensor]: list of sketch matrices, one per physical dimension,
            each of shape (physical_dims[i], sketch_dim).
    """
    if noise_type == "gaussian":
        sketch_matrices = [
            torch.randn((d, sketch_dim), device=device, dtype=dtype) for d in physical_dims
        ]
    elif noise_type == "rademacher":
        sketch_matrices = [
            torch.randint(0, 2, (d, sketch_dim), device=device, dtype=dtype) * 2 - 1
            for d in physical_dims
        ]
    elif noise_type == "one_hot":
        sketch_matrices = []
        for d in physical_dims:
            indices = torch.randint(0, d, (sketch_dim,), device=device)
            sketch = torch.nn.functional.one_hot(indices, num_classes=d).to(dtype)
            sketch = rearrange(sketch, "sk n -> n sk")
            sketch_matrices.append(sketch.contiguous())
    elif noise_type == "countsketch":
        sketch_matrices = []
        for d in physical_dims:
            signs = torch.randint(0, 2, (d,), device=device, dtype=dtype) * 2 - 1
            buckets = torch.randint(0, sketch_dim, (d,), device=device)
            S = torch.zeros((d, sketch_dim), device=device, dtype=dtype)
            S[torch.arange(d, device=device), buckets] = signs
            sketch_matrices.append(S)
    else:
        raise ValueError(f"Unsupported noise type: {noise_type}")

    return sketch_matrices


def random_TT(
    physical_dims: list[int],
    sketch_dim: int,
    noise_type: Literal["gaussian", "rademacher"] = "gaussian",
    orthogonalize_sketch: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """Generate a random TT with given physical dimensions and sketch bond dimensions.

    Returns:
        list[torch.Tensor]: list of TT cores. The cores have shapes
        [(1, N_0, k), (k, N_1, k), ..., (k, N_{d-2}, k), (k, N_{d-1}, 1)],
        where N_i=physical_dims[i] and k=sketch_dim.
    """
    tt_cores = []
    core_shapes = (
        [(1, physical_dims[0], sketch_dim)]
        + [(sketch_dim, physical_dims[i], sketch_dim) for i in range(1, len(physical_dims) - 1)]
        + [(sketch_dim, physical_dims[-1], 1)]
    )
    for shape in core_shapes:
        if noise_type == "gaussian":
            core = torch.randn(shape, dtype=dtype).to(device)
        elif noise_type == "rademacher":
            core = torch.randint(0, 2, shape, device=device, dtype=dtype) * 2 - 1
        else:
            raise ValueError(f"Unsupported noise type: {noise_type}")
        tt_cores.append(core)
    if orthogonalize_sketch:
        tt = TT(tt_cores)
        tt, _ = tt.orthogonalize(direction="right")
        tt_cores = tt.cores
    return tt_cores


def right_envs_KRPsketch(
    cores: list[torch.Tensor],
    sketch_matrices: list[torch.Tensor],
    until_core: int = 0,
    normalize: bool = False,
    compute_device: torch.device | None = None,
) -> list[torch.Tensor]:
    """Right envs of a TT compressed by KRP sketching.

    Args:
        until_core: Until which core (included) to compute the right envs.
            >= 1.
        normalize: Whether to normalize the envs along the sketch dimension to prevent overflow.

    Returns:
        list[torch.Tensor]: list of right envs, one per core.
            The i-th env represents the sketched contraction of cores[i+1:] and has shape
            (r_right_i, sketch_dim), where r_right_i is the right rank of core i.
    """
    compute_device = compute_device or cores[0].device
    storage_device = cores[0].device
    for c, sketch in zip(cores, sketch_matrices):
        assert c.shape[1] == sketch.shape[0], (
            f"Core physical dimension {c.shape[1]} does not match sketch input dimension {sketch.shape[0]}"
        )
    compressions = [torch.eye(1, device=storage_device, dtype=cores[0].dtype)]
    current = torch.ones(
        (1, sketch_matrices[-1].shape[1]), device=compute_device, dtype=cores[0].dtype
    )
    until_core = max(until_core, 1)
    for i in reversed(range(until_core, len(cores))):
        c = cores[i].to(compute_device)
        sketch = sketch_matrices[i].to(compute_device)
        current = contract("r n r_, n sk, r_ sk -> r sk", c, sketch, current)
        if normalize:
            # Normalize to prevent overflow. Doesn't change ID algorithm results.
            norms = torch.linalg.vector_norm(current, dim=0, keepdim=True)
            current = torch.where(norms > 0, current / norms, current)
        compressions.insert(0, current.to(storage_device))
    for i in reversed(range(1, until_core)):
        compressions.insert(
            0, torch.tensor(float("nan"), device=storage_device, dtype=cores[0].dtype)
        )  # placeholder for uncomputed compressions
    assert len(compressions) == len(cores), "Should return one env per core"
    return compressions


def right_envs_KRPsketch_on_hadamard(
    cores_a: list[torch.Tensor],
    cores_b: list[torch.Tensor],
    sketch_matrices: list[torch.Tensor],
    until_core: int = 1,
    normalize: bool = True,
    compute_device: torch.device | None = None,
) -> list[torch.Tensor]:
    """Right envs of the hadamard of two TTs compressed by KRP sketching.

    Args:
        until_core: Until which core (included) to compute the right envs.
            >= 1.
        normalize: Whether to normalize the envs along the sketch dimension to prevent overflow.

    Returns:
        list[torch.Tensor]: list of right envs, one per core.
            The i-th env represents the sketched contraction of cores_a[i+1:] * cores_b[i+1:] and
            has shape (r_a_right_i * r_b_right_i, sketch_dim), where r_right_i is the right
            rank of core i.
    """
    compute_device = compute_device or cores_a[0].device
    storage_device = cores_a[0].device
    order = len(cores_a)
    assert all(cores_a[i].shape[1] == cores_b[i].shape[1] for i in range(order)), (
        "Inconsistent physical dimension between the two TTs"
    )
    assert all(cores_a[i].shape[1] == sketch_matrices[i].shape[0] for i in range(order)), (
        "Inconsistent physical dimension with sketch matrix"
    )
    compressions = [torch.eye(1, device=storage_device, dtype=cores_a[0].dtype)]
    current = torch.ones(
        (1, sketch_matrices[-1].shape[1]), device=compute_device, dtype=cores_a[0].dtype
    )
    until_core = max(until_core, 1)
    for i in reversed(range(until_core, order)):
        core_a = cores_a[i].to(compute_device)  # (ra, n, ra_)
        core_b = cores_b[i].to(compute_device)  # (rb, n, rb_)
        sketch = sketch_matrices[i].to(compute_device)  # (n, sk)
        current = rearrange(
            current,
            "(ra_right rb_right) sk_right -> ra_right rb_right sk_right",
            ra_right=core_a.shape[2],
        )
        # The contraction should use the MatrixMult-Kronecker properties to do this efficiently
        current = contract(
            "ra n ra_, rb n rb_, n sk, ra_ rb_ sk -> ra rb sk", core_a, core_b, sketch, current
        )
        current = rearrange(current, "ra rb sk -> (ra rb) sk")
        if normalize:
            norms = torch.linalg.vector_norm(current, dim=0, keepdim=True)
            current = torch.where(norms > 0, current / norms, current)
        compressions.insert(0, current.to(storage_device))
    for i in reversed(range(1, until_core)):
        compressions.insert(
            0, torch.tensor(float("nan"), device=storage_device, dtype=cores_a[0].dtype)
        )  # placeholder for uncomputed compressions
    assert len(compressions) == order, "Should return one env per core"
    return compressions


def right_envs_TTsketch(
    cores: list[torch.Tensor],
    sketch_cores: list[torch.Tensor],
    until_core: int = 1,
    normalize: bool = False,
    compute_device: torch.device | None = None,
) -> list[torch.Tensor]:
    """Sketch the right-environments of a TT using another TT as the sketch.

    Args:
        until_core: Until which core (included) to compute the right envs. >= 1.
        normalize: Whether to normalize the envs along the sketch dimension to prevent overflow.

    Returns:
        list[torch.Tensor]: list of right envs, one per core.
            The i-th env represents the sketched contraction of cores[i+1:] and
            has shape (r_right_i, sketch_dim), where r_right_i is the right
            rank of core i.
    """
    compute_device = compute_device or cores[0].device
    storage_device = cores[0].device
    for c, sketch in zip(cores, sketch_cores):
        assert c.shape[1] == sketch.shape[1], (
            f"Core physical dimension {c.shape[1]} does not match sketch core physical dimension {sketch.shape[1]}"
        )
    current = torch.eye(1, device=compute_device, dtype=cores[0].dtype)
    compressions = [current]
    until_core = max(until_core, 1)
    for i in reversed(range(until_core, len(cores))):
        c = cores[i].to(compute_device)
        sketch = sketch_cores[i].to(compute_device)
        current = contract("r n r_, sk n sk_, r_ sk_ -> r sk", c, sketch, current)
        if normalize:
            # Normalize to prevent overflow. Doesn't change ID algorithm results.
            norms = torch.linalg.vector_norm(current, dim=0, keepdim=True)
            current = torch.where(norms > 0, current / norms, current)
        if i != 0:
            compressions.insert(0, current.to(storage_device))
    for i in reversed(range(1, until_core)):
        compressions.insert(
            0, torch.tensor(float("nan"), device=storage_device, dtype=cores[0].dtype)
        )  # placeholder for uncomputed compressions
    assert len(compressions) == len(cores), "Should return one env per core"
    return compressions


def right_envs_TTsketch_on_hadamard(
    cores_a: list[torch.Tensor],
    cores_b: list[torch.Tensor],
    sketch_cores: list[torch.Tensor],
    until_core: int = 0,
    normalize: bool = True,
    compute_device: torch.device | str | None = None,
) -> list[torch.Tensor]:
    """Sketch the right-environments of the hadamard of two TTs using another TT as the sketch.

    Args:
        until_core: Until which core (included) to compute the right envs. >= 1.
        normalize: Whether to normalize the envs along the sketch dimension to prevent overflow.

    Returns:
        list[torch.Tensor]: list of right envs, one per core.
            The i-th env represents the sketched contraction of cores_a[i+1:] * cores_b[i+1:] and
            has shape (r_a_right_i * r_b_right_i, sketch_dim), where r_right_i is the right
            rank of core i.
    """
    order = len(cores_a)
    assert all(cores_a[i].shape[1] == cores_b[i].shape[1] for i in range(order)), (
        "Inconsistent physical dimension between the two TTs"
    )
    assert all(cores_a[i].shape[1] == sketch_cores[i].shape[1] for i in range(order)), (
        "Inconsistent physical dimension with sketch core"
    )
    storage_device = cores_a[0].device
    compute_device = compute_device or cores_a[0].device
    current = torch.eye(1, device=compute_device, dtype=cores_a[0].dtype)
    compressions = [current]
    until_core = max(until_core, 1)
    for i in reversed(range(until_core, order)):
        core_a = cores_a[i].to(compute_device)  # (ra, n, ra_)
        core_b = cores_b[i].to(compute_device)  # (rb, n, rb_)
        sketch = sketch_cores[i].to(compute_device)  # (sk, n, sk_)
        current = rearrange(
            current,
            "(ra_right rb_right) sk_right -> ra_right rb_right sk_right",
            ra_right=core_a.shape[2],
        )
        # The contraction should use the MatrixMult-Kronecker properties to do this efficiently
        current = contract(
            "ra n ra_, rb n rb_, sk n sk_, ra_ rb_ sk_ -> ra rb sk",
            core_a,
            core_b,
            sketch,
            current,
            slice_over=["sk"],
            chunk_size=32,
        )
        current = rearrange(current, "ra rb sk -> (ra rb) sk")
        if normalize:
            norms = torch.linalg.vector_norm(current, dim=0, keepdim=True)
            current = torch.where(norms > 0, current / norms, current)
        compressions.insert(0, current.to(storage_device))
    for i in reversed(range(1, until_core)):
        compressions.insert(
            0, torch.tensor(float("nan"), device=storage_device, dtype=cores_a[0].dtype)
        )  # placeholder for uncomputed compressions
    assert len(compressions) == order, "Should return one env per core"
    return compressions
