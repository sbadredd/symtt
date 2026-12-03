from __future__ import annotations

import logging
from typing import Literal, Sequence, Union

import opt_einsum as oe
import torch

logger = logging.getLogger(__name__)


def compactify_pattern(equation: str) -> tuple[str, dict[str, str]]:
    """
    Convert an einops-style einsum pattern into a compact torch/opt_einsum-compatible equation.

    Einops patterns are more readable because they allow more than one letter for dimensions.
    But one might want to use the usual patterns (single-letter index labels) to run einsum with
      e.g. opt_einsum for performance reasons.
    This function converts the einops pattern to the usual pattern.

    For example, einops styles are like "b p1 p2 p3, p1 q1, p2 q2, p3 q3 -> b q1 q2 q3"
    which is equivalent to "abcd,be,cf,dg->aefg" in usual patterns.

    Keeps ellipses "..." as is, since they are supported by opt_einsum and torch.einsum.

    Currently, because of the limited alphabet, the function only works with up to 52 unique
    dimensions. For tensor trains, this means at most 25 cores, since each core has 2 rank dims,
    and there is one batch dim b and one variable dim N, totaling 25*2 + 2 = 52.

    Args:
        equation : A readable einsum pattern in einops style (allows more than one letter for
            dimensions).

    Returns:
        str: A compact einsum string with single-character axis labels, suitable
            for use with torch.einsum(...) or opt_einsum.contract(...).
        dict: A mapping from original dimension names to their compact labels.
    """
    lhs, rhs = equation.split("->")
    inputs = [part.strip().split() for part in lhs.split(",")]
    output = rhs.strip().split()

    symbols = {}
    alphabet = iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

    def encode(seq):
        out = []
        for s in seq:
            if s == "...":
                out.append("...")  # keep ellipses as is
                continue
            if s not in symbols:
                symbols[s] = next(alphabet)
            out.append(symbols[s])
        return "".join(out)

    encoded_inputs = [encode(seq) for seq in inputs]
    encoded_output = encode(output)
    cpattern = ",".join(encoded_inputs) + "->" + encoded_output
    return cpattern, symbols


def contract(
    equation: str,
    *tensors: torch.Tensor,
    backend: Literal["torch", "oe"] = "oe",
    slice_over: Sequence[str] = (),
    chunk_size: Union[int, Sequence[int]] = 1,
) -> torch.Tensor:
    equation, symbol_map = compactify_pattern(equation)
    slice_over = [symbol_map[s] for s in slice_over]
    if isinstance(chunk_size, int):
        chunk_sizes = [chunk_size] * len(slice_over)
    else:
        if len(chunk_size) != len(slice_over):
            raise ValueError(
                f"chunk_size sequence length ({len(chunk_size)}) must match "
                f"slice_over length ({len(slice_over)})."
            )
        chunk_sizes = list(chunk_size)
    if backend == "torch":
        if slice_over:
            logger.warning(
                "Slicing over symbols is not supported with torch backend. Ignoring slice_over argument."
            )
        return torch.einsum(equation, *tensors)
    elif backend == "oe":
        if slice_over:
            return sliced_oe_contract(
                equation,
                *tensors,
                optimize="optimal",
                sequenced_sym=slice_over,
                chunk_sizes=chunk_sizes,
            )
        return oe.contract(equation, *tensors)
    else:
        raise ValueError(f"Unsupported backend {backend}.")


OptimizeT = Union[str, Sequence[tuple[int, int]]]


def sliced_oe_contract(
    equation: str,
    *tensors: torch.Tensor,
    optimize: OptimizeT = "optimal",
    sequenced_sym: Sequence[str] = (),
    chunk_sizes: Sequence[int] = (),
    _depth=0,
) -> torch.Tensor:
    """Run oe.contract with a memory-aware fallback that sequentializes over the given symbols.

    If `oe.contract` fits in the available device memory, simply use it.
    Else, take the first symbol of `sequenced_symbols` and sequentialize over it. Calls
    recursively `sliced_contract` for each slice along that symbol, and concatenates
    (sum if the symbol is not in the output) the results.

    Args:
        equation: The einsum equation (must already be compact, see `compactify_pattern`).
        *tensors: The tensors to contract.
        optimize: The optimization strategy for `opt_einsum.contract`. Can be "optimal" or a
            pre-calculated path (list of pairs of indices to contract in order).
        sequenced_symbols: A list of symbols (dimensions) to sequentialize over if the operation
            is too large for the available device memory. The function will try sequentializing
            over the symbols in the given order until it finds a fit.
        chunk_sizes: Per-symbol chunk sizes, aligned with `sequenced_sym`. Each entry is the
            number of slices to process at once for the corresponding symbol. A value of 1
            (default) processes one slice at a time (minimum memory). Larger values trade
            memory for fewer kernel launches. When chunk_size > 1, the sliced dimension is
            kept (via narrow) rather than removed (via select).

    Returns:
        The result of the contraction as a torch.Tensor.
    """
    device = tensors[0].device
    # Base case: CPU or no symbols to slice
    if device.type == "cpu" or not sequenced_sym:
        return oe.contract(equation, *tensors, optimize=optimize)
    try:
        return oe.contract(equation, *tensors, optimize=optimize)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        pass  # will attempt sequentialization below
    logger.info(
        f"Attempted contraction that did not fit in device {device} memory. "
        f"Sequencing over {_depth + 1} symbol{('s' if _depth > 0 else '')}."
    )
    symbol = sequenced_sym[0]
    # Parse equation
    lhs, rhs = equation.split("->")
    input_parts = [part.strip() for part in lhs.split(",")]
    output_part = rhs.strip()
    if all(symbol not in part for part in input_parts):
        raise ValueError(f"Symbol '{symbol}' not found in any input part.")
    # Calculate size of the symbol and position in terms
    n_size = -1
    sym_pos_per_operand = []
    for i, part in enumerate(input_parts):
        if symbol in part:
            pos = part.index(symbol)
            sym_pos_per_operand.append(pos)
            n_size = tensors[i].shape[pos]
        else:
            sym_pos_per_operand.append(None)
    sym_is_contracted = symbol not in output_part
    sym_out_pos = output_part.index(symbol) if not sym_is_contracted else None

    chunk_size = chunk_sizes[0]
    remaining_chunk_sizes = chunk_sizes[1:]

    if chunk_size == 1:
        # Single-element slicing: use select (removes the dimension)
        reduced_input_parts = [part.replace(symbol, "") for part in input_parts]
        reduced_output_part = output_part.replace(symbol, "")
        reduced_equation = ",".join(reduced_input_parts) + "->" + reduced_output_part
        # Calculate optimal path once for the child slices
        example_tensors = [
            t.select(pos, 0) if pos is not None else t
            for t, pos in zip(tensors, sym_pos_per_operand)
        ]
        child_optimize, _ = oe.contract_path(reduced_equation, *example_tensors, optimize="optimal")
        del example_tensors
        result_acc = None
        for i in range(n_size):
            sliced_tensors = [
                t.select(pos, i) if pos is not None else t
                for t, pos in zip(tensors, sym_pos_per_operand)
            ]
            slice_result = sliced_oe_contract(
                reduced_equation,
                *sliced_tensors,
                optimize=child_optimize,
                sequenced_sym=sequenced_sym[1:],
                chunk_sizes=remaining_chunk_sizes,
                _depth=_depth + 1,
            )
            if sym_is_contracted:
                if result_acc is None:
                    result_acc = slice_result
                else:
                    result_acc.add_(slice_result)
            else:
                if result_acc is None:
                    out_shape = list(slice_result.shape)
                    out_shape.insert(sym_out_pos, n_size)
                    result_acc = torch.empty(
                        out_shape, dtype=slice_result.dtype, device=slice_result.device
                    )
                result_acc.select(sym_out_pos, i).copy_(slice_result)
    else:
        # Chunk slicing: use narrow (keeps the dimension)
        # The equation stays the same — the sliced dim just has size chunk_size.
        # Calculate optimal path once using a chunk-sized example
        first_chunk = min(chunk_size, n_size)
        example_tensors = [
            t.narrow(pos, 0, first_chunk) if pos is not None else t
            for t, pos in zip(tensors, sym_pos_per_operand)
        ]
        child_optimize, _ = oe.contract_path(equation, *example_tensors, optimize="optimal")
        del example_tensors
        result_acc = None
        for start in range(0, n_size, chunk_size):
            length = min(chunk_size, n_size - start)
            sliced_tensors = [
                t.narrow(pos, start, length) if pos is not None else t
                for t, pos in zip(tensors, sym_pos_per_operand)
            ]
            chunk_result = sliced_oe_contract(
                equation,
                *sliced_tensors,
                optimize=child_optimize,
                sequenced_sym=sequenced_sym[1:],
                chunk_sizes=remaining_chunk_sizes,
                _depth=_depth + 1,
            )
            if sym_is_contracted:
                if result_acc is None:
                    result_acc = chunk_result
                else:
                    result_acc.add_(chunk_result)
            else:
                if result_acc is None:
                    out_shape = list(chunk_result.shape)
                    out_shape[sym_out_pos] = n_size
                    result_acc = torch.empty(
                        out_shape, dtype=chunk_result.dtype, device=chunk_result.device
                    )
                result_acc.narrow(sym_out_pos, start, length).copy_(chunk_result)
    return result_acc
