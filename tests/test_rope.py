import pytest
import torch

from model.module import RopeEmbedding


def rotate_reference(x, positions, base):
    """把相邻两个特征视为复数，通过乘以单位复数独立验证旋转。"""
    dim = x.size(-1)
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
    frequency_denominators = base ** (
        torch.arange(dim // 2, dtype=torch.float64) * 2 / dim
    )
    angles = positions[..., None] / frequency_denominators
    rotation = torch.polar(torch.ones_like(angles), angles)
    rotated = pairs * rotation.unsqueeze(-3)
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)


@pytest.mark.parametrize("batched", [False, True], ids=["shared", "per_sample"])
def test_rope_forward_and_backward(batched):
    """Q 和 K 使用不同头数，分别验证共享位置和每个样本独立的位置。"""
    base = 256.0
    rope = RopeEmbedding(8, base=base)
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(2, 4, 5, 8, generator=rng, requires_grad=True)
    k = torch.randn(2, 1, 5, 8, generator=rng, requires_grad=True)
    positions = torch.arange(5)
    if batched:
        positions = torch.stack([positions, positions + 7])

    actual = rope(q, k, positions)
    expected = tuple(rotate_reference(x, positions, base) for x in (q, k))
    torch.testing.assert_close(actual, expected)
    grads = tuple(torch.randn(x.shape, generator=rng) for x in (q, k))
    torch.testing.assert_close(
        torch.autograd.grad(actual, (q, k), grads),
        torch.autograd.grad(expected, (q, k), grads),
    )


def test_rope_relative_positions():
    """同时平移 Q 和 K 的位置，点积应保持不变。"""
    rope = RopeEmbedding(8)
    rng = torch.Generator().manual_seed(7)
    q, k = torch.randn(2, 2, 3, 5, 8, generator=rng)
    positions = torch.arange(5)
    q1, k1 = rope(q, k, positions)
    q2, k2 = rope(q, k, positions + 10)
    torch.testing.assert_close(q1 @ k1.transpose(-2, -1), q2 @ k2.transpose(-2, -1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rope_preserves_norm_and_dtype(dtype):
    rope = RopeEmbedding(8)
    x = torch.arange(40, dtype=dtype).reshape(1, 1, 5, 8)
    y, _ = rope(x, x, torch.arange(5))
    assert y.dtype == dtype
    torch.testing.assert_close(y[..., 0, :], x[..., 0, :])
    torch.testing.assert_close(
        y.float().norm(dim=-1),
        x.float().norm(dim=-1),
        atol=1e-5,
        rtol=torch.finfo(dtype).eps * 2,
    )


def test_rope_frequency_buffer():
    rope = RopeEmbedding(8)
    assert "inv_freq" in dict(rope.named_buffers())
    assert "inv_freq" not in rope.state_dict()
    assert not list(rope.parameters())


def test_rope_rejects_odd_head_dim():
    with pytest.raises(ValueError, match="even"):
        RopeEmbedding(7)
