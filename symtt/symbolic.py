from __future__ import annotations

import sys
from typing import Literal, Optional, Sequence, TypeVar

import torch
from einops import rearrange, repeat

from symtt.base import TT, tt_svd


class SymTensor:
    """Tensor with named dimensions, to facilitate symbolic broadcasting."""

    def __init__(
        self,
        tensor: torch.Tensor,
        names: list[str],
        desc: Optional[str] = None,
    ):
        self.tensor = tensor
        self.names = names
        self.desc = desc
        assert len(tensor.shape) == len(names), "Tensor shape does not match number of names."

    def __call__(self, **named_indices: dict[str, int]) -> torch.Tensor:
        """Index the tensor by name."""
        full_ind = []
        for name in self.names:
            if name in named_indices:
                full_ind.append(named_indices[name])
            else:
                full_ind.append(slice(None))
        return self.tensor[tuple(full_ind)]

    def __repr__(self):
        desc = f"SymTensor(dims={self.tensor.shape}, names={self.names}, desc={self.desc})"
        return desc

    def __str__(self):
        desc = f"SymTensor(dims={self.tensor.shape}, names={self.names}, desc={self.desc})"
        return desc

    @property
    def named_dims(self) -> dict[str, int]:
        """Return the dimensions of the tensor by name."""
        return {name: self.dim_of_name(name) for name in self.names}

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the tensor."""
        return self.tensor.dtype

    def numel(self) -> int:
        return self.tensor.numel()

    def _constant_like(self, value: float) -> SymTensor:
        dtype = self.tensor.dtype if self.tensor.dtype.is_floating_point else None
        tensor = torch.full(self.tensor.shape, float(value), dtype=dtype, device=self.tensor.device)
        return SymTensor(tensor, self.names, desc=str(value))

    def __add__(self, other: SymTensor | int | float) -> SymTensor:
        """Add two SymTensors."""
        if isinstance(other, (int, float)):
            other = self._constant_like(other)
        x, y = broadcast_factors([self, other])
        return SymTensor(
            x.tensor + y.tensor,
            x.names,
            desc=binary_op_desc("+", self.desc, other.desc),
        )

    def __mul__(self, other: SymTensor | int | float) -> SymTensor:
        """Multiply two SymTensors."""
        if isinstance(other, (int, float)):
            other = self._constant_like(other)
        x, y = broadcast_factors([self, other])
        return SymTensor(
            x.tensor * y.tensor,
            x.names,
            desc=binary_op_desc("*", self.desc, other.desc),
        )

    def __sub__(self, other: SymTensor | int | float) -> SymTensor:
        """Subtract two SymTensors."""
        return self + (-other)

    def __neg__(self) -> SymTensor:
        """Negate a SymTensor."""
        return SymTensor(-self.tensor, self.names, desc=unary_op_desc("-", self.desc))

    def __invert__(self) -> SymTensor:
        """Invert a SymTensor (only works for boolean tensors)."""
        return SymTensor(~self.tensor, self.names, desc=unary_op_desc("~", self.desc))

    def __radd__(self, other: SymTensor | int | float) -> SymTensor:
        """Right-hand side element-wise addition of two SymTensors."""
        return self + other

    def __rsub__(self, other: SymTensor | int | float) -> SymTensor:
        """Right-hand side element-wise subtraction of two SymTensors."""
        return -self + other

    def __rmul__(self, other: SymTensor | int | float) -> SymTensor:
        """Right-hand side element-wise multiplication of two SymTensors."""
        return self * other

    def tt_svd(
        self,
        eps: float = 1e-6,
        rmax: int = sys.maxsize,
        verbose: bool = False,
        rtol: float | None = None,
        double: bool = False,
    ) -> SymTT:
        """Convert the SymTensor to a SymTT using TT-SVD.
        Args:
            eps: Relative truncation threshold per SVD step (overall error <= sqrt(d-1) * eps).
            absolute_tolerance: Singular values below this threshold are strictly cut.
            rmax: Maximum rank.
            rtol: If given, truncate on ``s_i >= rtol * s_0`` instead of on relative
                energy, ignoring ``eps``. Opt-in; see :func:`symtt.linalg.truncated_svd`.
            double: Decompose in float64 instead of float32. Opt-in: the float32 SVD
                resolves singular values only to ~1e-7 relative, which is a hard floor
                on any ``eps``/``rtol`` below that.
        Returns:
            SymTT: The TT-SVD of the tensor factor.
        """
        dense = self.tensor.double() if double else self.tensor.float()
        tt, _ = tt_svd(dense, eps=eps, rmax=rmax, verbose=verbose, rtol=rtol)
        return SymTT(
            tt,
            self.names,
            desc=self.desc,
        )

    def log(self, log_zero: float = -1e6) -> SymTensor:
        """Apply element-wise logarithm to the tensor factor."""
        # if not boolean tensor, raise error because there could be non-positive values
        if self.tensor.dtype != torch.bool:
            raise ValueError("Logarithm is only defined for boolean tensors in this context.")
        tensor = torch.where(
            self.tensor == 0,
            torch.tensor(log_zero, device=self.tensor.device),
            torch.tensor(0.0, device=self.tensor.device),
        )
        return SymTensor(tensor, self.names, desc=unary_op_desc("log", self.desc))

    def to(self, device: torch.device | None) -> SymTensor:
        """Move the tensor to the given device."""
        return SymTensor(self.tensor.to(device), self.names, self.desc)

    def dim_of_name(self, name: str) -> int:
        """Return the dimension of the given name."""
        return self.tensor.shape[self.names.index(name)]

    def marginalize(self) -> float:
        """Marginalize the tensor over all names."""
        return self.tensor.sum().item()

    def broadcast_to_dimensions(self, named_dimensions: list[tuple[str, int]]) -> SymTensor:
        """Broadcast the tensor to the given named dimensions (not in place).
        Repeat the tensor along the missing dimensions to match the given dimensions.
        Permutes the tensor to match the order of the provided named dimensions."""
        # Check that the tensor names are a subset of the given named dimensions,
        # and that the given dimensions match the tensor shape.
        target_names = [name for name, _ in named_dimensions]
        target_sizes = {name: size for name, size in named_dimensions}

        assert set(self.names).issubset(set(target_names)), (
            f"Tensor names {self.names} must be a subset of target names {target_names}"
        )
        for name, size in zip(self.names, self.tensor.shape):
            assert size == target_sizes[name], (
                f"Dimension {name} has size {size} but target requires {target_sizes[name]}"
            )
        pattern = " ".join(self.names) + " -> " + " ".join(target_names)
        result = repeat(self.tensor, pattern, **target_sizes)
        assert result.shape == tuple(target_sizes.values()), (
            f"Result shape {result.shape} does not match target sizes {target_sizes.values()}"
        )
        return SymTensor(result, target_names, self.desc)

    def permute_names(self, new_names_order: list[str], ignore_missing: bool = True) -> SymTensor:
        """Permute the names of the tensor factor.
        If ignore_missing is True, will ignore names that are not present in the new names order.
        If ignore_missing is False, will raise an error if names are missing."""
        assert set(self.names).issubset(set(new_names_order)), (
            f"Tensor names {self.names} must be a subset of new names order {new_names_order}"
        )
        if ignore_missing:
            new_names_order = [name for name in new_names_order if name in self.names]
        else:
            assert set(new_names_order) == set(self.names), (
                f"New names order {new_names_order} must be a permutation of tensor names {self.names}"
            )
        pattern = " ".join(self.names) + " -> " + " ".join(new_names_order)
        new_tensor = rearrange(self.tensor, pattern)
        return SymTensor(new_tensor, new_names_order, self.desc)


class SymTT:
    """SymTensor represented as a TT with named dimensions, to facilitate symbolic broadcasting."""

    def __init__(
        self,
        tt: TT,
        names: list[str],
        desc: Optional[str] = None,
    ):
        self.tt = tt
        self.names = names
        self.desc = desc
        assert len(names) == len(tt.cores), "Number of names does not match number of cores."

    def __repr__(self):
        desc = "SymTT "
        desc += f"for {self.desc} " if self.desc is not None else ""
        desc += f"with dimensions: {self.names}.\n"
        desc += "Uses " + repr(self.tt)
        return desc

    def __str__(self):
        return repr(self)

    def __call__(self, **named_indices: int) -> SymTT | torch.Tensor:
        """Index the TT factor by name. If not all names are provided, returns a new SymTT
        with the remaining dimensions.

        Contracts left-to-right for a left prefix of indexed names, right-to-left for a right
        suffix, and left-to-right through the middle for any internal indexed names. This avoids
        unnecessarily large intermediate bonds when indexed names are at the ends."""
        names_set = set(named_indices.keys())
        n = len(self.names)

        # Find left prefix and right suffix of indexed names
        left = 0
        while left < n and self.names[left] in names_set:
            left += 1
        right = n - 1
        while right >= left and self.names[right] in names_set:
            right -= 1

        # Contract left prefix (left-to-right)
        left_mat = None
        for i in range(left):
            sliced = self.tt.cores[i][:, named_indices[self.names[i]], :]
            left_mat = sliced if left_mat is None else left_mat @ sliced

        # Contract right suffix (right-to-left)
        right_mat = None
        for i in range(n - 1, right, -1):
            sliced = self.tt.cores[i][:, named_indices[self.names[i]], :]
            right_mat = sliced if right_mat is None else sliced @ right_mat

        # Middle: left-to-right sweep for internal indexed names
        to_be_absorbed = None
        remaining_cores, remaining_names = [], []
        for i in range(left, right + 1):
            name, core = self.names[i], self.tt.cores[i]
            if name in names_set:
                sliced = core[:, named_indices[name], :]
                to_be_absorbed = sliced if to_be_absorbed is None else to_be_absorbed @ sliced
            else:
                if to_be_absorbed is not None:
                    core = torch.einsum("ab, bcd -> acd", to_be_absorbed, core)
                    to_be_absorbed = None
                remaining_cores.append(core)
                remaining_names.append(name)

        if remaining_cores:
            if to_be_absorbed is not None:
                remaining_cores[-1] = torch.einsum(
                    "abc, cd -> abd", remaining_cores[-1], to_be_absorbed
                )
            if left_mat is not None:
                remaining_cores[0] = torch.einsum("ab, bcd -> acd", left_mat, remaining_cores[0])
            if right_mat is not None:
                remaining_cores[-1] = torch.einsum("abc, cd -> abd", remaining_cores[-1], right_mat)
            return SymTT(TT(remaining_cores), remaining_names)

        # No remaining cores — full evaluation
        result = left_mat
        if to_be_absorbed is not None:
            result = to_be_absorbed if result is None else result @ to_be_absorbed
        if right_mat is not None:
            result = right_mat if result is None else result @ right_mat
        assert result is not None, "If no cores left, there should be a running result."
        return result

    def batch_eval(self, named_indices: dict[str, torch.Tensor]) -> torch.Tensor:
        """Evaluate the TT at multiple fully-specified assignments.

        Args:
            named_indices: Maps each dimension name to a tensor of shape (...).

        Returns:
            Tensor of shape (...) with the TT value at each assignment.
        """
        if set(named_indices.keys()) != set(self.names):
            raise ValueError(
                f"Must provide indices for all dimensions. "
                f"Expected {self.names}, got {list(named_indices.keys())}."
            )
        indices = torch.stack([named_indices[name] for name in self.names], dim=-1)  # (..., d)
        return self.tt(indices)

    def to(self, device: torch.device | None) -> SymTT:
        """Move the tensor train to the given device."""
        return SymTT(self.tt.to(device), self.names, self.desc)

    @property
    def named_dims(self) -> dict[str, int]:
        """Return the dimensions ("column" shapes) of the tensor train by name."""
        return {name: self.dim_of_name(name) for name in self.names}

    @property
    def device(self) -> torch.device:
        """Return the device of the tensor train cores."""
        return self.tt.device

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the tensor."""
        return self.tt.dtype

    def physical_numel(self) -> int:
        return self.tt.physical_numel()

    def numel(self) -> int:
        return self.physical_numel()

    def num_params(self) -> int:
        return self.tt.num_params()

    def dim_of_name(self, name: str) -> int:
        """Return the dimension ("column" shape) of the given name."""
        return self.tt.dims[self.names.index(name)]

    def marginalize(
        self,
        names: list[str] = [],
        weights: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | SymTT:
        """Marginalize over the given names. If no names are given, marginalize over all names.

        Contracts left-to-right for a left prefix of marginalized names, right-to-left for a right
        suffix, and left-to-right through the middle for any internal marginalized names. This avoids
        unnecessarily large intermediate bonds when marginalized names are at the ends.

        If `weights` is provided, each marginalized core is contracted with the given 1D weight
        vector along dim=1 instead of being plainly summed. Must contain one key per marginalized
        name, each a 1D tensor of size `dim_of_name[name]`.

        This is the single-TT, single-weighting tool, and the one to use when keeping
        variables (the result stays a SymTT). For a *batch* of weightings, or to contract
        several SymTTs jointly without forming their product, use
        :func:`symtt.inner_products.weighted_inner` (which also tracks a log-scale).
        """
        if not names:
            names = self.names
        names_set = set(names)
        if weights is not None:
            assert set(weights.keys()) == names_set, (
                f"weights keys {set(weights.keys())} must match marginalized names {names_set}"
            )
            for name in names:
                w = weights[name]
                assert w.ndim == 1 and w.shape[0] == self.dim_of_name(name), (
                    f"weights[{name}] must be 1D of size {self.dim_of_name(name)}, "
                    f"got shape {tuple(w.shape)}"
                )

        def reduce_core(core: torch.Tensor, name: str) -> torch.Tensor:
            if weights is None:
                return core.sum(dim=1)
            return torch.einsum("rnR,n->rR", core, weights[name])

        n = len(self.names)

        # Find left prefix and right suffix of marginalized names
        # left = index of first remaining core
        # right = index of last remaining core
        left = 0
        while left < n and self.names[left] in names_set:
            left += 1
        right = n - 1
        while right >= left and self.names[right] in names_set:
            right -= 1

        # Contract left prefix (left-to-right)
        left_mat = None
        for i in range(left):
            mar = reduce_core(self.tt.cores[i], self.names[i])
            left_mat = mar if left_mat is None else left_mat @ mar

        # Contract right suffix (right-to-left)
        right_mat = None
        for i in range(n - 1, right, -1):
            mar = reduce_core(self.tt.cores[i], self.names[i])
            right_mat = mar if right_mat is None else mar @ right_mat

        # Middle: left-to-right sweep for internal marginalized names
        to_be_absorbed = None
        remaining_cores, remaining_names = [], []
        for i in range(left, right + 1):
            name, core = self.names[i], self.tt.cores[i]
            if name in names_set:
                mar_core = reduce_core(core, name)
                to_be_absorbed = mar_core if to_be_absorbed is None else to_be_absorbed @ mar_core
            else:
                if to_be_absorbed is not None:
                    core = torch.einsum("ab, bcd -> acd", to_be_absorbed, core)
                    to_be_absorbed = None
                remaining_cores.append(core)
                remaining_names.append(name)

        if remaining_cores:
            if to_be_absorbed is not None:
                remaining_cores[-1] = torch.einsum(
                    "abc, cd -> abd", remaining_cores[-1], to_be_absorbed
                )
            if left_mat is not None:
                remaining_cores[0] = torch.einsum("ab, bcd -> acd", left_mat, remaining_cores[0])
            if right_mat is not None:
                remaining_cores[-1] = torch.einsum("abc, cd -> abd", remaining_cores[-1], right_mat)
            return SymTT(TT(remaining_cores), remaining_names)

        # No remaining cores — full marginalization
        result = left_mat
        if to_be_absorbed is not None:
            result = to_be_absorbed if result is None else result @ to_be_absorbed
        if right_mat is not None:
            result = right_mat if result is None else result @ right_mat
        assert result is not None, "If no cores left, there should be a running result."
        return result

    def weight(self, named_weights: dict[str, torch.Tensor]) -> SymTT:
        """Apply element-wise physical weights to the tensor train.

        Args:
            named_weights: Maps each name to a 1D weight tensor of size `dim_of_name[name]`.
                Each core is multiplied with the corresponding weight vector along dim=1.

        Returns:
            SymTT: The weighted tensor train.
        """
        cores = []
        for name, core in zip(self.names, self.tt.cores):
            if name in named_weights:
                weight = named_weights[name]
                core = torch.einsum("abc, b -> abc", core, weight)
            cores.append(core)
        return SymTT(TT(cores), self.names)

    def __add__(self, other: SymTT | int | float | SymTensor) -> SymTT:
        """Add two SymTTs."""
        if isinstance(other, (int, float)):
            other = SymTT(self.tt.constant_like(other), self.names, desc=str(other))
        if isinstance(other, SymTensor):
            other = other.tt_svd()
        x, y = broadcast_factors([self, other])
        return SymTT(x.tt + y.tt, x.names, desc=binary_op_desc("+", self.desc, other.desc))

    def __mul__(self, other: SymTT | int | float | SymTensor) -> SymTT:
        """Multiply two SymTTs."""
        if isinstance(other, (int, float)):
            return SymTT(
                self.tt * other, self.names, desc=binary_op_desc("*", self.desc, str(other))
            )
        if isinstance(other, SymTensor):
            other = other.tt_svd()
        x, y = broadcast_factors([self, other])
        return SymTT(
            x.tt * y.tt, x.names, desc=binary_op_desc("*", self.desc, other.desc)
        )

    def __sub__(self, other: SymTT | int | float | SymTensor) -> SymTT:
        """Subtract two SymTTs."""
        return self + (-other)

    def __neg__(self) -> SymTT:
        """Negate a SymTT."""
        return SymTT(-self.tt, self.names, desc=unary_op_desc("-", self.desc))

    def __radd__(self, other: SymTT | int | float | SymTensor) -> SymTT:
        """Right-hand side element-wise addition of two SymTTs."""
        return self + other

    def __rsub__(self, other: SymTT | int | float | SymTensor) -> SymTT:
        """Right-hand side element-wise subtraction of two SymTTs."""
        return -self + other

    def __rmul__(self, other: SymTT | int | float | SymTensor) -> SymTT:
        """Right-hand side element-wise multiplication of two SymTTs."""
        return self * other

    def round(
        self,
        eps: float = 1e-6,
        rmax: int | list[int] = sys.maxsize,
        rtol: float | None = None,
    ) -> SymTT:
        """Round the tensor train to the given relative tolerance.
        Args:
            eps: Relative truncation threshold per SVD step (overall error <= sqrt(d-1) * eps).
            atol: Singular values below this threshold are strictly cut.
            rmax: Maximum rank.
            rtol: If given, truncate on ``s_i >= rtol * s_0`` instead of on relative
                energy, ignoring ``eps``. Opt-in; see :func:`symtt.linalg.truncated_svd`.
            device: Device to perform heavy computations on. The final result is returned on the
                original device.
        Returns:
            SymTT: The rounded tensor train.
        """
        tt, _ = self.tt.round(eps=eps, rmax=rmax, rtol=rtol)
        return SymTT(
            tt,
            self.names,
            self.desc,
        )

    def orthogonalize(
        self, direction: Literal["left", "right"] = "right", extract_scale: bool = False
    ) -> tuple[SymTT, torch.Tensor]:
        """Orthogonalize the TT into left- or right-canonical form.

        If extract_scale=False:
            Perform a plain QR sweep (no normalization), returns TT and a dummy log scale of 0.
        If extract_scale=True:
            During the QR sweep, normalize each R by r_scale = max(abs(R)) and accumulate
            log_scale += log(r_scale). Returns (TT, log_scale). The returned TT represents
            the original tensor scaled by exp(-log_scale) (i.e., scale is extracted).
            Used for numerical stability when followed by further sweeps (e.g. round()).
        """
        tt, scale = self.tt.orthogonalize(direction=direction, extract_scale=extract_scale)
        return SymTT(tt, self.names, self.desc), scale

    def extract_scale(self) -> tuple[SymTT, torch.Tensor]:
        tt, scale = self.tt.extract_scale()
        return SymTT(tt, self.names, self.desc), scale

    def full(self) -> SymTensor:
        """Reconstruct the tensor factor."""
        return SymTensor(self.tt.full(), self.names, desc=self.desc)

    def double(self) -> SymTT:
        """Convert the SymTT to double precision."""
        return SymTT(self.tt.double(), self.names, self.desc)

    def float(self) -> SymTT:
        """Convert the SymTT to single precision."""
        return SymTT(self.tt.float(), self.names, self.desc)

    def broadcast_to_dimensions(self, named_dimensions: list[tuple[str, int]]) -> SymTT:
        """Broadcast the tensor train to the given named dimensions (not in place).
        For TensorTrain, this means inserting Identity cores at the missing dimensions.
        Notice that we cannot permute the cores to match the order of the provided
        named dimensions. So, if a permutation is needed, we raise an error."""
        # Check that the tensor train names are a subset of the given named dimensions,
        # and that the given dimensions match the tensor train shape.
        target_names = [name for name, _ in named_dimensions]
        target_sizes = {name: size for name, size in named_dimensions}

        assert set(self.names).issubset(set(target_names)), (
            f"SymTT names {self.names} must be a subset of target names {target_names}"
        )
        # Check that existing dimension sizes match
        for name, core in zip(self.names, self.tt.cores):
            assert core.shape[1] == target_sizes[name], (
                f"Dimension {name} has size {core.shape[1]} but target requires {target_sizes[name]}"
            )

        # Check that the order of existing names matches the target order
        # Extract existing names in the order they appear in target_names
        existing_names_in_order = [name for name in target_names if name in self.names]
        if existing_names_in_order != self.names:
            raise ValueError(
                f"Cannot permute SymTT cores. Current order: {self.names}, "
                f"target order requires: {existing_names_in_order}"
            )

        # Build new cores list by inserting IdentityCores at appropriate positions
        new_cores = []
        original_ranks = self.tt.ranks
        core_idx = 0  # Index into original cores

        for target_idx, target_name in enumerate(target_names):
            if target_name in self.names:
                # This is an existing core, add it as-is
                new_cores.append(self.tt.cores[core_idx])
                core_idx += 1
            else:
                # This is a missing dimension, insert an IdentityCore
                # The rank at this position is the output rank of the previous core
                # (or input rank of the next core, which is the same)
                rank_at_pos = original_ranks[core_idx]  # r[k] where k is the position
                missing_size = target_sizes[target_name]

                # Create IdentityCore: shape (r[k], N, r[k])
                # Each slice [:, i, :] for i in [0, N) should be an identity matrix
                # Create identity matrix and broadcast it along the middle dimension
                identity_matrix = torch.eye(
                    rank_at_pos,
                    dtype=self.tt.cores[0].dtype,
                    device=self.tt.cores[0].device,
                )
                identity_core = repeat(identity_matrix, "r r2 -> r n r2", n=missing_size)
                new_cores.append(identity_core)

        # Create new TensorTrain with updated cores
        new_tensor_train = TT(new_cores)

        return SymTT(new_tensor_train, target_names, self.desc)

T = TypeVar("T", SymTensor, SymTT)


def broadcast_factors(
    factors: Sequence[T],
    name_order: Optional[list[str]] = None,
) -> list[T]:
    """Broadcast factors between each other (not in place).

    Collects the named dimensions from all the factors, then broadcasts the factors to the given
    named dimensions. Ignores names that are not present in the factors.

    If no name_order is provided, will use the order appearing in the factors
    (with priority given to the first factors).
    """
    if name_order is None:
        name_order = factors[0].names.copy()
        for f in factors[1:]:
            for name in f.names:
                if name not in name_order:
                    name_order.append(name)
    name_to_dim = {name: f.dim_of_name(name) for f in factors for name in f.names}
    named_dimensions = [(name, name_to_dim[name]) for name in name_order if name in name_to_dim]
    return [f.broadcast_to_dimensions(named_dimensions) for f in factors]


def binary_op_desc(op: str, desc1: Optional[str], desc2: Optional[str]) -> str | None:
    """Generate a description for a binary operation between two factors."""
    if desc1 is None or desc2 is None:
        return None
    return f"({desc1} {op} {desc2})"


def unary_op_desc(op: str, desc: Optional[str]) -> str | None:
    """Generate a description for a unary operation on a factor."""
    if desc is None:
        return None
    return f"({op}{desc})"
