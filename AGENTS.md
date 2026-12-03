# AGENTS.md

Guidance for AI coding agents (and humans) working on symtt.

## Setup and commands

The project uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # install dependencies
uv run pytest                            # run the test suite
uv run pytest tests/test_ops.py -k tci   # run a subset
uv run pytest --cov=symtt                # with coverage
uv run ruff check . && uv run ruff format .   # lint and format (CI checks both)
```

## Layout

- `symtt/base.py`: `TT`, a plain tensor train (cores only, no names), `tt_svd`, `tt_inner`.
- `symtt/symbolic.py`: `SymTensor` / `SymTT`, tensors whose dimensions have names, and
  `broadcast_factors`. A SymTT's variable order is fixed by its cores: broadcasting can
  insert variables but never reorder existing ones.
- `symtt/ops/`: recompressed Hadamard products (`hround`, `hatt`, `tci`, `rsi`) on `TT`s, and
  `multiply`, which applies them to SymTTs.
- `symtt/inner_products.py`, `symtt/decode.py`: weighted inner products and top-k decoding
  of SymTTs.
- `symtt/sketch.py`, `symtt/maxvol.py`, `symtt/linalg.py`, `symtt/contract.py`: building
  blocks.

Algorithms work on `TT`s; the symbolic layer handles names and broadcasting, then calls them.
Keep that split: a new algorithm takes and returns `TT`s, plus a SymTT entry point only if
it is useful (as `ops.multiply` does).

## Coding principles

Readability comes first. When in doubt, pick the version that is easiest to read.

- **KISS**: prefer the simplest solution that works. Avoid clever code and needless indirection.
- **YAGNI**: build what is needed now. No speculative abstractions, options, or extension
  points for hypothetical future use.
- **Locality of behavior**: keep the code that defines a behavior close to where it is used,
  so a reader can understand a unit by looking at it, without jumping across many files.

These principles also apply to requests, not just code. When a feature request or task could be
solved more simply another way, or seems unlikely to be needed, say so before implementing it,
so the maintainer can confirm or adjust the plan. Raise it briefly, don't refuse: the final call
is the maintainer's.

### Python version

symtt supports Python 3.9 and later (CI tests 3.9 and 3.12). Start modules with
`from __future__ import annotations`, as all of them do, and avoid syntax newer than 3.9
outside annotations (e.g. `match`, or `X | Y` in `isinstance`).

### Docstrings and types

- Use type hints on function signatures.
- Every public function or class gets a docstring, but keep it minimal: if the types and
  names already make the meaning clear, a one-line docstring is enough.
- Add longer explanations (and `Args:` / `Returns:` sections, Google style) only when they
  tell the reader something the signature does not, e.g. the reasoning behind an algorithm,
  its accuracy guarantees, or the paper it comes from.

### Algorithms from papers

When you implement an algorithm from the literature, cite the paper in the module docstring
(`References:`) and add a row to the "Algorithms and references" table in `README.md`. When
you port code from another project, say so in the module docstring and reproduce its license
notice in `LICENSE` if its license requires it (as for teneva's maxvol).

### Tests

Test each function against a definition rather than against its own output: a dense
reference (`full()` and `torch.einsum`), or the property that defines it (e.g. `B[I] = I`
for maxvol). Use float64 so tolerances can be tight, and check the regime that matters in
practice: for recompression operators, `rmax` below the exact rank, not only the exact case.
Random tests are seeded by `tests/conftest.py`; helpers live in `tests/helpers.py`.

## Branches

Work happens on a branch off an up-to-date `main`
(`git fetch && git switch -c <branch> origin/main`). Small documentation-only changes may be
committed directly to `main`. Name branches by kind: `feat/<name>`, `bug/<name>`,
`test/<name>`, `ref/<name>`, `docs/<name>`, `misc/<name>`.

## Issues and pull requests

- **One PR addresses one change.** Bundle minor fixes in the same area only, and mention them
  in the description.
- **Log bugs you run into in an issue**, with a minimal reproduction, rather than fixing them
  in an unrelated PR. Search the existing issues first (`gh issue list --search`).
- Link the issue in the PR body with `Closes #N`.
- PRs are squash-merged, so the PR title becomes the commit message on `main`: make it a
  clear summary of the change.
- PR descriptions follow `.github/pull_request_template.md` loosely (**Why**, **How**,
  **Testing & risks**); a one-line answer per section is fine for small changes.
- **Show user-visible changes with a short example**: for API changes, the call before and
  after; for bug fixes, a minimal reproduction of the old and new behavior. Examples must
  actually run: paste the real output, don't write it from memory.
