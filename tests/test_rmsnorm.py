import pytest
import torch
from torch import nn

from model.module import RMSNorm


@pytest.mark.parametrize("shape", [(8,), (3, 8), (2, 5, 8)])
def test_rmsnorm_matches_pytorch(shape):
    """用非全一权重检查前向结果、输入梯度和权重梯度。"""
    norm = RMSNorm(shape[-1], eps=1e-4)
    reference = nn.RMSNorm(shape[-1], eps=1e-4)
    assert dict(norm.named_parameters()).keys() == {"weight"}
    torch.testing.assert_close(norm.weight, torch.ones(shape[-1]))
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(-1, 2, shape[-1]))
        reference.weight.copy_(norm.weight)

    rng = torch.Generator().manual_seed(42)
    x = torch.randn(shape, generator=rng, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    actual = norm(x)
    expected = reference(x_ref)
    torch.testing.assert_close(actual, expected)

    grad = torch.randn(shape, generator=rng)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(norm.weight.grad, reference.weight.grad)


def test_rmsnorm_zero_input():
    norm = RMSNorm(4)
    x = torch.zeros(2, 4, requires_grad=True)
    y = norm(x)
    torch.testing.assert_close(y, torch.zeros_like(x))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rmsnorm_large_input(dtype):
    """300 的平方超出 FP16 范围，归一化时应使用更高精度。"""
    x = torch.tensor([[300, -400, 0, 100]], dtype=dtype)
    expected = nn.RMSNorm(4, eps=1e-6)(x.float())
    torch.testing.assert_close(RMSNorm(4)(x), expected.to(dtype))
