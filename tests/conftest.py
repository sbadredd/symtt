import pytest
import torch


@pytest.fixture(autouse=True)
def _seed():
    """Deterministic random tensors in every test."""
    torch.manual_seed(0)
