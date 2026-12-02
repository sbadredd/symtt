import torch

from symtt import TT, tt_svd


def test_tensor_train_init():
    """Test TensorTrain initialization."""
    cores = [
        torch.randn(1, 2, 3),
        torch.randn(3, 4, 5),
        torch.randn(5, 6, 1),
    ]
    tt = TT(cores)
    assert len(tt.cores) == 3
    assert tt.ranks == [1, 3, 5, 1]


def test_tensor_train_multiply():
    """Test element-wise multiplication of two TensorTrains."""
    tensor1 = torch.randn(2, 3)
    tensor2 = torch.randn(2, 3)
    tt1, _ = tt_svd(tensor1, eps=1e-10)
    tt2, _ = tt_svd(tensor2, eps=1e-10)
    tt_product = tt1 * tt2
    product_reconstructed = tt_product.full()
    expected = tensor1 * tensor2
    assert torch.allclose(
        product_reconstructed,
        expected,
        atol=1e-5,
    )


def test_tensor_train_multiply_3d():
    """Test multiplication for 3D tensors."""
    tensor1 = torch.randn(2, 3, 4)
    tensor2 = torch.randn(2, 3, 4)
    tt1, _ = tt_svd(tensor1, eps=1e-10)
    tt2, _ = tt_svd(tensor2, eps=1e-10)
    tt_product = tt1 * tt2
    product_reconstructed = tt_product.full()
    expected = tensor1 * tensor2
    assert torch.allclose(product_reconstructed, expected, atol=1e-4)


def test_tensor_train_neg():
    """Test negation of a TensorTrain."""
    tensor = torch.randn(2, 3)
    tt, _ = tt_svd(tensor, eps=1e-10)
    tt_neg = -tt
    neg_reconstructed = tt_neg.full()
    expected = -tensor
    assert torch.allclose(
        neg_reconstructed,
        expected,
        atol=1e-5,
    )


def test_tensor_train_add():
    """Test element-wise addition of two TensorTrains."""
    tensor1 = torch.randn(2, 3)
    tensor2 = torch.randn(2, 3)
    tt1, _ = tt_svd(tensor1, eps=1e-10)
    tt2, _ = tt_svd(tensor2, eps=1e-10)
    tt_sum = tt1 + tt2
    sum_reconstructed = tt_sum.full()
    expected = tensor1 + tensor2
    assert torch.allclose(
        sum_reconstructed,
        expected,
        atol=1e-5,
    )


def test_tensor_train_add_3d():
    """Test addition for 3D tensors."""
    tensor1 = torch.randn(2, 3, 4)
    tensor2 = torch.randn(2, 3, 4)
    tt1, _ = tt_svd(tensor1, eps=1e-10)
    tt2, _ = tt_svd(tensor2, eps=1e-10)
    tt_sum = tt1 + tt2
    sum_reconstructed = tt_sum.full()
    expected = tensor1 + tensor2
    assert torch.allclose(
        sum_reconstructed,
        expected,
        atol=1e-5,
    )


def test_tensor_train_add_single_core():
    """Test addition for single core (d=1) case."""
    tensor1 = torch.randn(5)
    tensor2 = torch.randn(5)
    tt1, _ = tt_svd(tensor1.unsqueeze(0), eps=1e-10)
    tt2, _ = tt_svd(tensor2.unsqueeze(0), eps=1e-10)
    tt_sum = tt1 + tt2
    sum_reconstructed = tt_sum.full()
    expected = tensor1 + tensor2
    assert torch.allclose(sum_reconstructed.squeeze(0), expected, atol=1e-4)


def test_tensor_train_compatible():
    """Test compatibility check."""
    cores1 = [torch.randn(1, 2, 3), torch.randn(3, 4, 1)]
    cores2 = [torch.randn(1, 2, 3), torch.randn(3, 4, 1)]
    tt1 = TT(cores1)
    tt2 = TT(cores2)
    assert tt1.compatible(tt2) is True

    cores3 = [torch.randn(1, 2, 3), torch.randn(3, 5, 1)]  # Different shape
    tt3 = TT(cores3)
    assert tt1.compatible(tt3) is False

    cores4 = [torch.randn(1, 2, 1)]  # Different number of cores
    tt4 = TT(cores4)
    assert tt1.compatible(tt4) is False


def test_tensor_train_round_tt():
    """Test round_tt compression."""
    tensor = torch.randn(3, 4, 5)
    tt, _ = tt_svd(tensor, eps=1e-10)
    EPS = 1e-10
    tt_rounded, error = tt.round(
        eps=EPS,
    )
    modes = len(tensor.shape)
    assert error <= EPS * modes, f"Error {error} exceeds expected bound {EPS * modes}"
    rounded_reconstructed = tt_rounded.full()
    # After rounding, should still approximate the original
    assert torch.allclose(rounded_reconstructed, tensor, atol=1e-4)
    tensor2 = torch.randn(3, 4, 5)
    tt2, _ = tt_svd(tensor2, eps=1e-10)
    tt_product, _ = (tt * tt2).round(
        eps=1e-10,
    )
    product_reconstructed = tt_product.full()
    expected = tensor * tensor2
    assert torch.allclose(
        product_reconstructed,
        expected,
        atol=1e-4,
    )


def test_tensor_train_round_tt_with_rmax():
    """Test round_tt with max rank limit."""
    tensor = torch.randn(3, 4, 5)
    tt, _ = tt_svd(tensor, eps=1e-10)
    tt_rounded, _ = tt.round(eps=1e-6, rmax=2)
    # Check that ranks are limited
    assert all(r <= 2 for r in tt_rounded.ranks[1:-1])


def test_tensor_train_to_device():
    """Test moving TensorTrain to a device."""
    cores = [torch.randn(1, 2, 3), torch.randn(3, 4, 1)]
    tt = TT(cores)
    if torch.cuda.is_available():
        tt_cuda = tt.to(torch.device("cuda"))
        assert tt_cuda.cores[0].device.type == "cuda"
    # Test CPU device explicitly
    tt_cpu = tt.to(torch.device("cpu"))
    assert tt_cpu.cores[0].device.type == "cpu"


def test_tt_svd():
    """Test tt_svd with error tolerances."""
    tensor = torch.randn(2, 3, 4)
    tt, _ = tt_svd(
        tensor,
        eps=1e-6,
    )
    reconstructed = tt.full()
    # Should approximate the original within tolerance
    assert torch.allclose(
        tensor,
        reconstructed,
        atol=1e-4,
    )


def test_tt_svd_2d():
    """Test tt_svd for 2D tensor."""
    torch.manual_seed(0)
    tensor = torch.randn(3, 4)
    tt, _ = tt_svd(
        tensor,
        eps=1e-6,
    )
    reconstructed = tt.full()
    assert torch.allclose(
        tensor,
        reconstructed,
        atol=1e-5,
    )


def test_tt_svd_with_max_rank():
    """Test tt_svd with max_rank parameter."""
    tensor = torch.randn(3, 4, 5)
    tt, _ = tt_svd(tensor, eps=1e-6, rmax=2)
    # Check that ranks don't exceed max_rank
    assert all(r <= 2 for r in tt.ranks[1:-1])


def test_tt_svd_large_eps():
    """Test tt_svd with large epsilon (more compression)."""
    tensor = torch.randn(3, 4, 5)
    EPS = 0.1
    tt, error = tt_svd(
        tensor,
        eps=EPS,
    )
    modes = len(tensor.shape)
    assert error <= EPS * modes, f"Error {error} exceeds expected bound {EPS * modes}"
    reconstructed = tt.full()
    # With large eps, should still be reasonably close
    assert torch.allclose(
        tensor,
        reconstructed,
        atol=1e-4,
    )


def test_tt_svd_small_eps():
    """Test tt_svd with small epsilon (less compression, more accuracy)."""
    tensor = torch.randn(2, 3, 4)
    EPS = 1e-10
    tt, error = tt_svd(tensor, eps=EPS)
    modes = len(tensor.shape)
    assert error <= EPS * modes, f"Error {error} exceeds expected bound {EPS * modes}"
    reconstructed = tt.full()
    # With small eps, should be very close
    assert torch.allclose(
        tensor,
        reconstructed,
        atol=1e-4,
    )


def test_tensor_train_multiply_incompatible():
    """Test that multiplication raises error for incompatible shapes."""
    cores1 = [torch.randn(1, 2, 3), torch.randn(3, 4, 1)]
    cores2 = [torch.randn(1, 3, 3), torch.randn(3, 4, 1)]  # Different shape
    tt1 = TT(cores1)
    tt2 = TT(cores2)
    try:
        _ = tt1 * tt2
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_tensor_train_add_incompatible():
    """Test that addition raises error for incompatible shapes."""
    cores1 = [torch.randn(1, 2, 3), torch.randn(3, 4, 1)]
    cores2 = [torch.randn(1, 3, 3), torch.randn(3, 4, 1)]  # Different shape
    tt1 = TT(cores1)
    tt2 = TT(cores2)
    try:
        _ = tt1 + tt2
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
