"""Sketch distributions, maxvol right environments, and input validation."""

import pytest
import torch

from symtt import TT
from symtt.maxvol import right_envs_tts_maxvol
from symtt.ops import hatt, hatt_iterative, rsi, tci
from symtt.sketch import one_cluster_basis_sketch, random_TT

from helpers import rand_tt

DIMS = [3, 4, 2, 5]


@pytest.mark.parametrize("noise", ["gaussian", "rademacher", "one_hot", "countsketch"])
def test_krp_sketch_distributions(noise):
    mats = one_cluster_basis_sketch(DIMS, sketch_dim=6, noise_type=noise, dtype=torch.float64)
    assert [m.shape for m in mats] == [(d, 6) for d in DIMS]
    if noise == "rademacher":
        assert all(set(m.unique().tolist()) <= {-1.0, 1.0} for m in mats)
    if noise == "one_hot":
        assert all(torch.equal(m.sum(0), torch.ones(6, dtype=m.dtype)) for m in mats)
    if noise == "countsketch":  # one signed entry per row
        assert all(torch.equal(m.abs().sum(1), torch.ones(m.shape[0], dtype=m.dtype)) for m in mats)


def test_krp_sketch_rejects_unknown_noise():
    with pytest.raises(ValueError):
        one_cluster_basis_sketch(DIMS, sketch_dim=6, noise_type="pink")


@pytest.mark.parametrize("noise", ["gaussian", "rademacher"])
@pytest.mark.parametrize("orth", [True, False])
def test_random_tt_sketch(noise, orth):
    cores = random_TT(
        DIMS, sketch_dim=4, noise_type=noise, orthogonalize_sketch=orth, dtype=torch.float64
    )
    tt = TT(cores)
    assert tt.dims == DIMS
    assert max(tt.ranks) <= 4
    assert torch.isfinite(tt.full()).all()


@pytest.mark.parametrize("op", ["hadamard", "sum"])
@pytest.mark.parametrize("selection", ["maxvol", "QR"])
@pytest.mark.parametrize("skip_orth", [False, True])
def test_right_envs_maxvol(op, selection, skip_orth):
    tts = [rand_tt(DIMS, 3), rand_tt(DIMS, 2)]
    rmax = 5
    envs, path = right_envs_tts_maxvol(
        tts, op=op, rmax=rmax, until_core=0, selection=selection, skip_orthogonalization=skip_orth
    )
    assert path.shape == (len(DIMS),)
    assert all(0 <= int(i) < d for i, d in zip(path, DIMS))
    for k, tt in enumerate(tts):
        # envs[k][j] is the environment to the right of core j: (right rank of core j, pivots)
        assert len(envs[k]) == len(DIMS)
        for j, env in enumerate(envs[k]):
            assert env.shape[0] == tt.cores[j].shape[2]
            assert env.shape[1] <= rmax
        assert envs[k][-1].shape == (1, 1)


def test_right_envs_maxvol_rejects_bad_options():
    tts = [rand_tt(DIMS, 2), rand_tt(DIMS, 2)]
    with pytest.raises(ValueError):
        right_envs_tts_maxvol(tts, op="max")
    with pytest.raises(ValueError):
        right_envs_tts_maxvol(tts, selection="random")


def test_ops_reject_bad_inputs():
    a, b = rand_tt(DIMS, 2), rand_tt(DIMS, 2)
    c = rand_tt([3, 4, 2, 6], 2)
    with pytest.raises(ValueError):
        rsi([a], verbose=False)  # needs two factors
    with pytest.raises(ValueError):
        rsi([a, c], verbose=False)  # incompatible
    with pytest.raises(ValueError):
        rsi([a, b.full()], verbose=False)  # not a TT
    with pytest.raises(ValueError):
        hatt(a, c)
    with pytest.raises(ValueError):
        hatt(a, b.full())
    with pytest.raises(ValueError):
        tci([a, b], verbose=False, maxvol_selection="random")


def test_hatt_iterative_with_krp_sketch_falls_back_to_single_pass(caplog):
    a, b = rand_tt(DIMS, 2), rand_tt(DIMS, 2)
    ref = a.full() * b.full()
    with caplog.at_level("WARNING"):
        out = hatt_iterative(a, b, nswp=3, rmax=64, sketch_type="KRP")
    assert "only implemented for TT sketch" in caplog.text
    assert ((out.full() - ref).norm() / ref.norm()) < 1e-6
