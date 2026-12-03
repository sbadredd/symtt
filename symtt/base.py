from __future__ import annotations

import logging
import math
import sys
from functools import reduce
from operator import mul
from typing import Literal

import torch
from einops import rearrange
from tqdm import tqdm

from symtt.linalg import truncated_svd
from symtt.contract import compactify_pattern, contract

logger = logging.getLogger(__name__)


class TT:
    """
    Tensor Train representation of a tensor.

    A tensor train represents a tensor T of shape (n[0], n[1], ..., n[d-1]) as a sequence
    of 3D tensors (cores) G[0], G[1], ..., G[d-1] where:
    - G[k] has shape (r[k], n[k], r[k+1]) for k = 0, ..., d-1

    The TT-ranks are r[0], r[1], ..., r[d] with r[0] = r[d] = 1.

    The tensor element T[i[0], i[1], ..., i[d-1]] is computed as:
    G[0][0, i[0], :] @ G[1][:, i[1], :] @ ... @ G[d-1][:, i[d-1], 0]
    """

    def __init__(self, cores: list[torch.Tensor]):
        self.cores = cores
        assert all(core.ndim == 3 for core in cores), "All cores must be 3D tensors."
        assert cores[0].shape[0] == 1, "First core must have left rank 1."
        assert cores[-1].shape[2] == 1, "Last core must have right rank 1."
        assert all(cores[i].shape[2] == cores[i + 1].shape[0] for i in range(len(cores) - 1)), (
            "Incompatible bond ranks between cores."
        )
        ranks = [core.shape[0] for core in cores] + [1]
        self.ranks = ranks  # (d+1,)

    def __repr__(self):
        desc = f"TT with {len(self.cores)} cores on device {self.device}\n"
        desc += f"ranks {self.ranks}\n"
        desc += f"and dims {self.dims}.\n"
        desc += f"Use {self.num_params()} parameters to encode {self.physical_numel()} elements. "
        desc += f"Compression ratio: {self.physical_numel() / self.num_params():.1f}x"
        return desc

    def __str__(self):
        return repr(self)

    def __call__(self, index: torch.Tensor) -> torch.Tensor:
        """Evaluate the TT at the given multi-index. Index should be of shape (..., d)."""
        if index.shape[-1] != len(self.cores):
            raise ValueError(f"Index trailing dimension must be {len(self.cores)}.")
        res = self.cores[0][0, index[..., 0], :]  # (..., r1)
        M = len(self.cores)
        for k in range(1, M):
            next_core = self.cores[k][:, index[..., k], :]  # (r_k, ..., r_{k+1})
            res = contract("... r, r ... rnext -> ... rnext ", res, next_core)
        return res.squeeze(-1)

    def batch_eval(self, indices: torch.Tensor) -> torch.Tensor:
        """Evaluate the TT at multiple indices. indices shape: (B, d)."""
        if indices.ndim != 2 or indices.shape[1] != len(self.cores):
            raise ValueError(f"Indices must be a 2D tensor of shape (B, {len(self.cores)}).")
        res = self.cores[0][0, indices[:, 0], :]  # (B, r1)
        for k in range(1, len(self.cores)):
            res = torch.einsum("bl,lbr->br", res, self.cores[k][:, indices[:, k], :])
        return res.squeeze(-1)

    def to(self, device: torch.device | None) -> TT:
        """Move the tensor train to the given device."""
        return TT([core.to(device) for core in self.cores])

    @property
    def dims(self) -> list[int]:
        """Return the dimensions of the original tensor."""
        return [core.shape[1] for core in self.cores]

    @property
    def device(self) -> torch.device:
        """Return the device of the tensor train."""
        return self.cores[0].device

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the tensor train."""
        return self.cores[0].dtype

    def num_params(self) -> int:
        """Return the number of parameters in the tensor train."""
        return sum(core.numel() for core in self.cores)

    def physical_numel(self) -> int:
        """Return the number of elements in the original tensor."""
        return reduce(mul, self.dims, 1)

    def full(self) -> torch.Tensor:
        """Reconstruct the full tensor of shape (n[0], n[1], ..., n[d-1]) from the TT-cores."""
        result = self.cores[0][0, :, :]  # (n[0], r[1])
        for k in range(1, len(self.cores)):
            # (n[0], ..., n[k-1], r[k]) @ (r[k], n[k], r[k+1]) -> (n[0], ..., n[k], r[k+1])
            result = torch.einsum("...i,ijk->...jk", result, self.cores[k])
        result = result[..., 0]  # (n[0], ..., n[d-1])
        return result

    def double(self) -> TT:
        """Convert the TT to double precision."""
        return TT([core.double() for core in self.cores])

    def float(self) -> TT:
        """Convert the TT to single precision."""
        return TT([core.float() for core in self.cores])

    def __mul__(self, other: TT | int | float | torch.Tensor) -> TT:
        """Element-wise multiplication of two TTs by doing the kronecker product of the cores."""
        if isinstance(other, (int, float)):
            # multiply the first core by the scalar
            first_core = self.cores[0] * other
            return TT([first_core] + self.cores[1:])
        if isinstance(other, torch.Tensor):
            other, _ = tt_svd(other)
        if not self.compatible(other):
            raise ValueError("TTs must have compatible shapes.")
        new_cores = []
        for c1, c2 in zip(self.cores, other.cores):
            # c1: (r1, n, r2)
            # c2: (R1, n, R2)
            # new core is (r1*R1, n, r2*R2)
            r1, n, r2 = c1.shape
            R1, _, R2 = c2.shape
            new_core = c1[:, None, :, :, None] * c2[None, :, :, None, :]
            new_core = new_core.reshape(r1 * R1, n, r2 * R2)
            new_cores.append(new_core)
        return TT(new_cores)

    def __sub__(self, other: TT | int | float | torch.Tensor) -> TT:
        """Element-wise subtraction of two TTs."""
        return self + (-other)

    def __neg__(self) -> TT:
        """Negate the TT (multiply one core by -1)."""
        core_0 = -self.cores[0]
        return TT([core_0] + self.cores[1:])

    def constant_like(self, value: float) -> TT:
        """Exact rank-1 TT with the same dims, dtype and device, equal to `value` everywhere."""
        cores = [torch.ones(1, n, 1, dtype=self.dtype, device=self.device) for n in self.dims]
        cores[0] = cores[0] * value
        return TT(cores)

    def __add__(self, other: TT | int | float | torch.Tensor) -> TT:
        """Element-wise addition of two TTs."""
        if isinstance(other, (int, float)):
            other = self.constant_like(other)
        if isinstance(other, torch.Tensor):
            other, _ = tt_svd(other)
        if not self.compatible(other):
            raise ValueError("TTs must have compatible shapes.")
        # Edge case: Single core (d=1) -> Standard element-wise addition
        if len(self.cores) == 1:
            return TT([self.cores[0] + other.cores[0]])
        new_cores = []
        d = len(self.cores)
        for k, (c1, c2) in enumerate(zip(self.cores, other.cores)):
            r1_in, n, r1_out = c1.shape
            r2_in, _, r2_out = c2.shape
            if k == 0:
                # First core: Horizontal concatenation
                # (1, n, r1) | (1, n, r2) -> (1, n, r1+r2)
                new_core = torch.cat([c1, c2], dim=2)
            elif k == d - 1:
                # Last core: Vertical concatenation
                # (r1, n, 1) / (r2, n, 1) -> (r1+r2, n, 1)
                new_core = torch.cat([c1, c2], dim=0)
            else:
                # Middle cores: Block diagonal construction
                # Input ranks sum (dim 0) and Output ranks sum (dim 2)
                new_core = torch.zeros(
                    (r1_in + r2_in, n, r1_out + r2_out),
                    dtype=c1.dtype,
                    device=c1.device,
                )
                # Place c1 in top-left
                new_core[:r1_in, :, :r1_out] = c1
                # Place c2 in bottom-right
                new_core[r1_in:, :, r1_out:] = c2
            new_cores.append(new_core)
        return TT(new_cores)

    def __radd__(self, other: TT | int | float | torch.Tensor) -> TT:
        """Right-hand side element-wise addition of two TTs."""
        return self + other

    def __rsub__(self, other: TT | int | float | torch.Tensor) -> TT:
        """Right-hand side element-wise subtraction of two TTs."""
        return -self + other

    def __rmul__(self, other: TT | int | float | torch.Tensor) -> TT:
        """Right-hand side element-wise multiplication of two TTs."""
        return self * other

    def compatible(self, other: TT) -> bool:
        """Check if two TTs are compatible for element-wise operations."""
        if len(self.cores) != len(other.cores):
            return False
        if self.dims != other.dims:
            return False
        return True

    def round(
        self,
        eps: float = 1e-10,
        rmax: int | list[int] = sys.maxsize,
        verbose: bool = False,
        rtol: float | None = None,
    ) -> tuple[TT, float]:
        """Round a TT tensor to a specified accuracy and maximum rank.

        Args:
            tt (TT): The input TT tensor to be rounded.
            eps (float, optional): Relative truncation threshold applied at each of the d-1
                    SVD steps, so the overall relative error is at most sqrt(d-1) * eps.
                    Defaults to 1e-10.
            rmax (int or list[int], optional): Maximum rank(s) for the rounded TT.
                    Can be a single integer applied to all cores or a list specifying max rank for
                    each core. Defaults to sys.maxsize.
            verbose (bool, optional): If True, displays progress during rounding. Defaults to False.

        Returns:
            TT: The rounded TT tensor.
            float: The relative Frobenius error of the rounding.
        """
        # if rmax is a list, make sure the length matches the rank lenght of the core, and the first and last entry are 1
        cores = self.cores.copy()
        M = len(cores)
        if isinstance(rmax, list):
            if len(rmax) != M + 1:
                raise ValueError("Length of rmax list must match the number of cores + 1.")
            if rmax[0] != 1 or rmax[-1] != 1:
                raise ValueError("First and last entries of rmax list must be 1.")
        else:
            rmax = [1] + [rmax] * (M - 1) + [1]

        # Right-to-left orthogonalization (QR sweep)
        tt, log_scale = self.orthogonalize(direction="right", extract_scale=True)
        cores = tt.cores

        # energy tracking for relative error estimation
        current_total_energy = (torch.norm(cores[0]) ** 2).item()
        total_lost_energy = 0.0

        # Left-to-Right Compression (SVD Sweep)
        for k in tqdm(range(M - 1), desc="SVD sweep", disable=not verbose):
            core = cores[k]
            rk, n, _ = core.shape
            core_flat = rearrange(core, "rk n rold -> (rk n) rold")

            U, s, Vt, step_lost = truncated_svd(core_flat, eps=eps, rmax=rmax[k + 1], rtol=rtol)
            total_lost_energy += step_lost

            rank = U.shape[1]
            cores[k] = rearrange(U, "(rk n) r -> rk n r", rk=rk, n=n, r=rank)
            cores[k + 1] = torch.einsum("ij, jkl -> ikl", torch.diag(s) @ Vt, cores[k + 1])

        # Reinject the log_scale
        avg_log_scale = log_scale / M
        scale_factor = torch.exp(avg_log_scale)

        for i in range(M):
            cores[i] *= scale_factor

        if current_total_energy > 0:
            relative_error = math.sqrt(total_lost_energy / current_total_energy)
        else:
            relative_error = 0.0

        return TT(cores), relative_error

    def reinject_log_scale(self, log_scale: torch.Tensor) -> TT:
        """Reinject a global log-scale factor by distributing it evenly across cores."""
        M = len(self.cores)
        avg_log_scale = log_scale / M
        scale_factor = torch.exp(avg_log_scale)
        cores = [c * scale_factor for c in self.cores]
        return TT(cores)

    def extract_scale(self) -> tuple[TT, torch.Tensor]:
        log_scale = torch.tensor(0.0, device=self.cores[0].device)
        cores = self.cores.copy()
        for i, core in enumerate(cores):
            r_scale = core.abs().max()
            if r_scale > 0:
                core = core / r_scale
                log_scale = log_scale + torch.log(r_scale)
            cores[i] = core
        return TT(cores), log_scale

    def orthogonalize(
        self,
        direction: Literal["left", "right"] = "right",
        extract_scale: bool = False,
        distribute_scale: bool = True,
    ) -> tuple[TT, torch.Tensor]:
        """Orthogonalize the TT into left- or right-canonical form.

        If extract_scale or distribute_scale, during the QR sweep, normalize each R by
        `r_scale = max(abs(R))` and accumulate `log_scale += log(r_scale)`.
            If extract_scale, return the scale extracted (i.e., the returned TT represents the
            original tensor scaled by exp(-log_scale)).
            If not extract_scale, but distribute_scale, reinject the scale at the end by
            distributing it evenly across cores.

        If not extract_scale and not distribute_scale:
            Perform a plain QR sweep (no normalization), returns TT and a dummy log scale of 0.
        """
        if direction not in ("left", "right"):
            raise ValueError('direction must be "left" or "right"')

        cores = self.cores.copy()
        device = cores[0].device
        M = len(cores)
        if M == 1:
            log_scale = torch.tensor(0.0, device=device)
            return TT(cores), log_scale

        log_scale = torch.tensor(0.0, device=device)

        if direction == "left":
            # Left-to-right QR sweep
            for k in range(M - 1):
                core = cores[k]  # (r_k, n_k, r_{k+1})
                n = core.shape[1]
                core_flat = rearrange(core, "rk n rnext -> (rk n) rnext")  # (rk*n, rkp1)
                Q, R = torch.linalg.qr(core_flat, mode="reduced")  # (rk*n, r_new), (r_new, rkp1)
                if extract_scale or distribute_scale:
                    r_scale = R.abs().max()
                    if r_scale > 0:
                        R = R / r_scale
                        log_scale = log_scale + torch.log(r_scale)
                cores[k] = rearrange(Q, "(rk n) r -> rk n r", n=n)
                cores[k + 1] = torch.einsum("ab, bnc -> anc", R, cores[k + 1])

        else:
            for k in range(M - 1, 0, -1):
                core = cores[k]  # (r_k, n_k, r_{k+1})
                n = core.shape[1]
                core_flat = rearrange(core, "rk n rnext -> (n rnext) rk")  # (n*rkp1, rk)
                Q, R = torch.linalg.qr(core_flat, mode="reduced")  # (n*rkp1, r_new), (r_new, rk)
                if extract_scale or distribute_scale:
                    r_scale = R.abs().max()
                    if r_scale > 0:
                        R = R / r_scale
                        log_scale = log_scale + torch.log(r_scale)
                cores[k] = rearrange(Q.T, "r (n rnext) -> r n rnext", n=n)
                cores[k - 1] = torch.einsum("anb, cb -> anc", cores[k - 1], R)

        tt_out = TT(cores)
        if not extract_scale and distribute_scale:
            tt_out = tt_out.reinject_log_scale(log_scale)
            log_scale = torch.tensor(0.0, device=device)
        return tt_out, log_scale


def tt_svd(
    tensor: torch.Tensor,
    eps: float = 1e-6,
    rmax: int = sys.maxsize,
    verbose: bool = False,
    rtol: float | None = None,
) -> tuple[TT, float]:
    """Convert a full tensor to a TT format using sequential SVDs.

    Args:
        tensor (torch.Tensor): The input full tensor to be converted.
        eps (float, optional): Relative truncation threshold applied at each of the d-1 SVD
            steps, so the overall relative error is at most sqrt(d-1) * eps. Defaults to 1e-6.
        rmax (int, optional): Maximum rank for the truncated SVD at each step. Defaults to sys.maxsize.
        verbose (bool, optional): If True, displays progress during conversion. Defaults to False.

    Returns:
        TT: The resulting TT representation of the input tensor.
        float: The relative Frobenius error ``||tensor - tt|| / ||tensor||``.
    """
    dims = tensor.shape
    total_energy = (torch.norm(tensor) ** 2).item()
    accumulated_loss = 0.0

    X = tensor  # remainder
    ranks = [1]
    cores = []
    for k in tqdm(range(len(dims) - 1), desc="TT-SVD", disable=not verbose):
        X_k = X.reshape(ranks[k] * dims[k], -1)
        U, s, Vt, step_lost = truncated_svd(X_k, eps=eps, rmax=rmax, rtol=rtol)
        accumulated_loss += step_lost
        rank = U.shape[1]
        core_k = rearrange(U, "(rk n) r -> rk n r", rk=ranks[k], n=dims[k], r=rank)
        cores.append(core_k)
        X = torch.diag(s) @ Vt  # (r[k+1], n[k+1]*...)
        ranks.append(rank)
    ranks.append(1)
    last_core = X.reshape(ranks[-2], dims[-1], ranks[-1])
    cores.append(last_core)
    relative_error = math.sqrt(accumulated_loss / total_energy) if total_energy > 0 else 0.0
    return TT(cores), relative_error


def batch_indexed_hadamard(
    tts: list[TT],
    indices: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the element-wise (Hadamard) product of TTs at batched indices.

    Args:
        tts: List of TT tensors with compatible shapes.
        indices: Integer tensor of shape (B, d).

    Returns:
        Tensor of shape (B,).
    """
    if any(tt.dims != tts[0].dims for tt in tts):
        raise ValueError("Dimension mismatch: tensors must have the same shape.")

    M = len(tts)
    B = indices.shape[0]
    res = torch.eye(1, device=tts[0].device, dtype=tts[0].dtype).unsqueeze(0).expand(B, 1, 1)
    for k, cores_i in enumerate(zip(*(tt.cores for tt in tts))):
        sliced = [core[:, indices[:, k], :] for core in cores_i]  # each (r_in, B, r_out)
        sliced = [s.permute(1, 0, 2) for s in sliced]  # each (B, r_in, r_out)
        ps = [s.shape[1] for s in sliced]
        res = res.reshape(B, *ps)
        # "b p0 p1 ... pM, b p0 q0, b p1 q1, ..., b pM qM -> b q0 q1 ... qM"
        pattern_left = (
            " ".join(["b"] + [f"p{i}" for i in range(M)])
            + ", "
            + ", ".join([f"b p{i} q{i}" for i in range(M)])
        )
        pattern_right = " ".join(["b"] + [f"q{i}" for i in range(M)])
        pattern = pattern_left + " -> " + pattern_right
        cpattern, _ = compactify_pattern(pattern)
        res = torch.einsum(cpattern, res, *sliced)
    return res.squeeze()


def tt_inner(
    tts: list[TT],
) -> torch.Tensor:
    """Compute the inner product of a list of TT tensors.

    Uses Matrix-Kronecker properties to simplify computation.
    """
    # validate all tts
    if not all(isinstance(tt, TT) for tt in tts):
        raise ValueError("Inputs must be TT instances.")

    if any(tt.dims != tts[0].dims for tt in tts):
        raise ValueError("Dimension mismatch: tensors must have the same shape.")

    res = torch.eye(1, device=tts[0].device, dtype=tts[0].dtype)
    M = len(tts)
    for cores_i in zip(*(tt.cores for tt in tts)):
        ps = [core.shape[0] for core in cores_i]
        res = res.reshape(ps)
        # "p1 p2 ... pM, p1 N q1, p2 N q2, ..., pM N qM -> q1 q2 ... qM"
        pattern_left = (
            " ".join([f"p{i}" for i in range(M)])
            + ", "
            + ", ".join([f"p{i} N q{i}" for i in range(M)])
        )
        pattern_right = " ".join([f"q{i}" for i in range(M)])
        pattern = pattern_left + " -> " + pattern_right
        cpattern, _ = compactify_pattern(pattern)
        res = torch.einsum(cpattern, res, *cores_i)
    return res.squeeze()
