# symtt

Symbolic tensor trains in PyTorch. Every dimension of a tensor train (TT) has a name, so you
can multiply, add and contract TTs over different sets of variables (as long as their variable orders are compatible), the way you would with
factors of a graphical model. Broadcasting is handled for you: a factor that does not depend
on a variable gets an identity core at that position.

`symtt` is the tensor-train layer behind [APRICOT](https://github.com/sbadredd/apricot)
([paper](https://arxiv.org/abs/2611.13862)), but it does not depend on it.

## Install

```bash
pip install git+https://github.com/sbadredd/symtt.git
# or, from a checkout
uv sync && uv run pytest
```

## What is inside

| Module | Contents |
| --- | --- |
| `symtt.base` | `TT`: cores, `full()`, `round()`, `+`, `*` (exact Hadamard product), batched indexing; `tt_svd`, `tt_inner`. |
| `symtt.symbolic` | `SymTensor` (dense, named dims) and `SymTT` (TT, named dims): broadcasting arithmetic, evaluation, `marginalize` (optionally weighted), `weight`, `round`, `permute_names`; `broadcast_factors`. |
| `symtt.ops` | Recompressed Hadamard products with a rank cap `rmax` and tolerance `eps`: `hround` (TT-Round), `hatt` / `hatt_iterative` (HaTT), `tci` (cross interpolation), `rsi` (randomized sketched interpolation). `multiply` applies any of them to a list of SymTTs, broadcasting first. |
| `symtt.inner_products` | `inner`, `weighted_inner`: contract several SymTTs jointly without forming their product, with batched per-variable weights and a log-scale for numerical range. |
| `symtt.decode` | `topk`: approximate top-k assignments of a SymTT by beam search. |
| `symtt.sketch`, `symtt.maxvol`, `symtt.linalg` | Building blocks: Khatri-Rao and TT sketches, maxvol pivoting, truncated/robust SVD and QR, prrLDU. |
| `symtt.contract` | `contract`: einsum with readable multi-letter (einops-style) index names, backed by opt_einsum. |

## Example

```python
import torch
from symtt import SymTensor, weighted_inner
from symtt.decode import topk
from symtt.ops import multiply

# Two factors over different variables: f(x, y) and g(y, z)
f = SymTensor(torch.rand(4, 5), ["x", "y"]).tt_svd()
g = SymTensor(torch.rand(5, 3), ["y", "z"]).tt_svd()

h = f * g                       # exact product, broadcast to names ["x", "y", "z"]
print(h.names, h.tt.ranks)

# Same product with ranks capped (method: "hround", "hatt", "tci", "rsi", ...)
h_approx = multiply([f, g], method="hround", rmax=2)

# Sum out every variable, or weight some of them first (one weighting, one TT)
total = h.marginalize()
h_y = h.marginalize(["x", "z"], weights={"x": torch.rand(4), "z": torch.rand(3)})

# A batch of 32 weightings over several factors, without forming f * g
w = {"x": torch.rand(32, 4), "y": torch.rand(32, 5), "z": torch.rand(32, 3)}
mantissa, log_scale = weighted_inner([f, g], w, var_order=["x", "y", "z"])  # value = mantissa * exp(log_scale)

# Most likely assignments (if the TT encodes some likelihood or truth degree)
assignments, values = topk(h, k=3)
```

## Citation

If you use symtt in your work, please cite the paper it was developed for:

```bibtex
@inproceedings{badreddine2026where,
  title     = {Where to Approximate in Neurosymbolic Inference?},
  author    = {Badreddine, Samy and van Krieken, Emile and Serafini, Luciano and Vergari, Antonio},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  eprint    = {2611.13862},
  archivePrefix = {arXiv}
}
```

## License

MIT, see [LICENSE](LICENSE).
