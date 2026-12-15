import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps 

    def _norm(self, x: torch.Tensor) -> torch.Tensor: 
        inv_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return  x * inv_rms 

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        if dtype in [torch.float16, torch.bfloat16]:
            x = x.float()
        x = self._norm(x)
        return (self.weight * x).to(dtype)


class RopeEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("head dim must be even")

        inv_freq = 1.0 / base ** (
            torch.arange(0, head_dim, 2,dtype=torch.float32) / head_dim
        )
        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False
        )

    def forward(self, 
                q: torch.Tensor, 
                k: torch.Tensor, 
                positions_id:torch.Tensor
                ):
        # [T] 或 [B, T]，所有注意力头共享位置
        if positions_id.ndim == 1:
            positions_id = positions_id.unsqueeze(0)
        # inv_freq: D/2
        freqs = positions_id.float().unsqueeze(-1) * self.inv_freq

        # freqs:[B,T,D/2]
        cos = freqs.cos().unsqueeze(1)
        sin = freqs.sin().unsqueeze(1)

        q = self.apply_rotation(q, cos, sin)
        k = self.apply_rotation(k, cos, sin)

        return q, k
    
    @staticmethod
    def apply_rotation(x: torch.Tensor, cos, sin):
        dtype = x.dtype
        x = x.float()
        x_even = x[...,0::2]
        x_odd = x[...,1::2]

        y_even = x_even * cos - x_odd * sin 
        y_odd = x_even * sin + x_odd * cos 

        y = torch.stack((y_even, y_odd), dim=-1).flatten(-2)
        return y.to(dtype)