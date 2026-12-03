"""SymTensor / SymTT: named broadcasting, arithmetic, indexing, weighting, conversions."""

import pytest
import torch

from symtt import SymTensor, SymTT, broadcast_factors

from helpers import rand_symtt, rel_err

DX, DY, DZ = 3, 4, 5


def _fg():
    """f(x, y) and g(y, z) as dense SymTensors and exact (float64) SymTTs."""
    f = SymTensor(torch.rand(DX, DY, dtype=torch.float64), ["x", "y"])
    g = SymTensor(torch.rand(DY, DZ, dtype=torch.float64), ["y", "z"])
    return f, g, f.tt_svd(eps=0.0, double=True), g.tt_svd(eps=0.0, double=True)


def _xyz(t: SymTensor) -> torch.Tensor:
    """Dense tensor of t over (x, y, z), broadcasting missing variables."""
    full = SymTensor(torch.zeros(DX, DY, DZ, dtype=torch.float64), ["x", "y", "z"])
    _, tb = broadcast_factors([full, t], name_order=["x", "y", "z"])
    return tb.tensor.expand(DX, DY, DZ)


# ---------------------------------------------------------------- broadcasting


@pytest.mark.parametrize(
    "op, ref",
    [
        (lambda a, b: a + b, lambda f, g: f[:, :, None] + g[None]),
        (lambda a, b: a - b, lambda f, g: f[:, :, None] - g[None]),
        (lambda a, b: a * b, lambda f, g: f[:, :, None] * g[None]),
    ],
)
def test_binary_ops_broadcast_over_union_of_names(op, ref):
    f, g, ft, gt = _fg()
    expected = ref(f.tensor, g.tensor)
    dense = op(f, g)
    assert dense.names == ["x", "y", "z"]
    assert torch.allclose(dense.tensor, expected)
    tt = op(ft, gt)
    assert isinstance(tt, SymTT) and tt.names == ["x", "y", "z"]
    assert torch.allclose(tt.full().tensor, expected)
    # SymTT combined with a dense SymTensor operand
    mixed = op(ft, g)
    assert (
        rel_err(mixed.full().tensor, expected) < 1e-5
    )  # SymTensor operand goes through float32 TT-SVD


@pytest.mark.parametrize(
    "op",
    [
        lambda a: a + 2.5,
        lambda a: 2.5 + a,
        lambda a: a - 2.5,
        lambda a: 2.5 - a,
        lambda a: 3 * a,
        lambda a: a * 3,
        lambda a: -a,
    ],
)
def test_scalar_ops_are_exact(op):
    f, _, ft, _ = _fg()
    expected = op(f.tensor)
    assert torch.allclose(op(f).tensor, expected, atol=1e-12)
    res = op(ft)
    assert res.tt.dtype == torch.float64
    assert torch.allclose(res.full().tensor, expected, atol=1e-12)


def test_broadcast_factors_name_order_and_dims():
    f, g, ft, gt = _fg()
    fb, gb = broadcast_factors([ft, gt], name_order=["x", "y", "z"])
    assert fb.names == gb.names == ["x", "y", "z"]
    assert fb.named_dims == {"x": DX, "y": DY, "z": DZ}
    # broadcasting inserts identity cores: values are constant along the new variable
    full = fb.full().tensor  # (x, y, z)
    assert torch.allclose(full, f.tensor[:, :, None].expand(DX, DY, DZ))
    assert torch.allclose(gb.full().tensor, g.tensor[None].expand(DX, DY, DZ))
    # dense factors can be broadcast to any order
    fdb, _ = broadcast_factors([f, g], name_order=["z", "y", "x"])
    assert torch.allclose(fdb.tensor.expand(DZ, DY, DX), f.tensor.T[None].expand(DZ, DY, DX))


def test_symtt_variable_order_is_fixed():
    """A TT's cores fix the order of its variables: broadcasting cannot swap them."""
    _, _, ft, _ = _fg()
    with pytest.raises(ValueError):
        ft.broadcast_to_dimensions([("y", DY), ("x", DX)])


def test_broadcast_to_dimensions_and_permute():
    f, _, ft, _ = _fg()
    out = ft.broadcast_to_dimensions([("v", 2), ("x", DX), ("w", 3), ("y", DY)])
    assert out.names == ["v", "x", "w", "y"]
    assert torch.allclose(out.full().tensor, f.tensor[None, :, None, :].expand(2, DX, 3, DY))
    p = f.permute_names(["y", "x"])
    assert p.names == ["y", "x"] and torch.allclose(p.tensor, f.tensor.T)


# ---------------------------------------------------------------- SymTensor


def test_symtensor_basics():
    f, _, _, _ = _fg()
    assert f.named_dims == {"x": DX, "y": DY}
    assert f.dim_of_name("y") == DY
    assert f.numel() == DX * DY
    assert f.dtype == torch.float64
    assert torch.allclose(f(x=1), f.tensor[1])
    assert torch.allclose(f(y=2), f.tensor[:, 2])
    assert f(x=1, y=2) == f.tensor[1, 2]
    assert float(f.marginalize()) == pytest.approx(f.tensor.sum().item())
    assert f.to(torch.device("cpu")).tensor.device.type == "cpu"
    assert "SymTensor" in repr(f) and str(f)


def test_symtensor_boolean_ops():
    b = SymTensor(torch.tensor([[True, False], [False, True]]), ["x", "y"])
    assert torch.equal((~b).tensor, ~b.tensor)
    log = b.log(log_zero=-50.0)
    assert torch.equal(log.tensor, torch.tensor([[0.0, -50.0], [-50.0, 0.0]]))
    with pytest.raises(ValueError):
        SymTensor(torch.rand(2, 2), ["x", "y"]).log()


def test_tt_svd_float32_default_and_double_opt_in():
    f, _, _, _ = _fg()
    assert f.tt_svd().tt.dtype == torch.float32
    exact = f.tt_svd(eps=0.0, double=True)
    assert exact.tt.dtype == torch.float64
    assert torch.allclose(exact.full().tensor, f.tensor, atol=1e-12)
    capped = f.tt_svd(rmax=1)
    assert max(capped.tt.ranks) == 1


# ---------------------------------------------------------------- SymTT


def test_symtt_indexing():
    stt = rand_symtt({"a": 3, "b": 4, "c": 2, "d": 5}, 3)
    full = stt.full().tensor
    # all names -> scalar
    assert torch.allclose(stt(a=1, b=2, c=0, d=4), full[1, 2, 0, 4])
    # prefix, suffix and middle subsets -> SymTT over the remaining names
    for idx, expected, names in [
        (dict(a=1), full[1], ["b", "c", "d"]),
        (dict(d=3), full[..., 3], ["a", "b", "c"]),
        (dict(b=2, c=1), full[:, 2, 1], ["a", "d"]),
        (dict(a=0, d=2), full[0, :, :, 2], ["b", "c"]),
    ]:
        sub = stt(**idx)
        assert isinstance(sub, SymTT) and sub.names == names
        assert torch.allclose(sub.full().tensor, expected)


def test_symtt_batch_eval():
    stt = rand_symtt({"a": 3, "b": 4, "c": 2}, 3)
    full = stt.full().tensor
    idx = {n: torch.randint(0, d, (7,)) for n, d in stt.named_dims.items()}
    assert torch.allclose(stt.batch_eval(idx), full[idx["a"], idx["b"], idx["c"]])
    with pytest.raises(ValueError):
        stt.batch_eval({"a": idx["a"]})


def test_symtt_weight_matches_dense():
    stt = rand_symtt({"a": 3, "b": 4, "c": 2}, 3)
    w = {"a": torch.rand(3, dtype=torch.float64), "c": torch.rand(2, dtype=torch.float64)}
    expected = stt.full().tensor * w["a"][:, None, None] * w["c"][None, None, :]
    weighted = stt.weight(w)
    assert weighted.names == stt.names
    assert torch.allclose(weighted.full().tensor, expected)
    # weighting then summing == weighted marginalization
    assert torch.allclose(
        weighted.marginalize(["a", "c"]).full().tensor,
        stt.marginalize(["a", "c"], weights=w).full().tensor,
    )


def test_symtt_round_orthogonalize_extract_scale():
    stt = rand_symtt({"a": 3, "b": 4, "c": 2, "d": 3}, 3)
    full = stt.full().tensor
    doubled = stt + stt
    rounded = doubled.round(eps=1e-12)
    assert max(rounded.tt.ranks) == 3
    assert torch.allclose(rounded.full().tensor, 2 * full)
    assert max(stt.round(rmax=1).tt.ranks) == 1
    for direction in ("left", "right"):
        q, log_scale = stt.orthogonalize(direction=direction, extract_scale=True)
        assert q.names == stt.names
        assert torch.allclose(q.full().tensor * log_scale.exp(), full)
    scaled, log_scale = stt.extract_scale()
    assert torch.allclose(scaled.full().tensor * log_scale.exp(), full)
    assert torch.allclose(stt.full().tensor, full), "extract_scale modified the SymTT"


def test_symtt_sizes_and_conversions():
    stt = rand_symtt({"a": 3, "b": 4}, 2)
    assert stt.named_dims == {"a": 3, "b": 4}
    assert stt.physical_numel() == stt.numel() == 12
    assert stt.num_params() == stt.tt.num_params()
    assert stt.float().dtype == torch.float32 and stt.float().double().dtype == torch.float64
    assert stt.to(torch.device("cpu")).device.type == "cpu"
    assert "SymTT" in repr(stt) and str(stt)


def test_descriptions_compose():
    f = SymTensor(torch.rand(2, 2), ["x", "y"], desc="f")
    g = SymTensor(torch.rand(2, 2), ["x", "y"], desc="g")
    assert "f" in (f * g).desc and "g" in (f * g).desc
    assert "f" in (-f).desc
