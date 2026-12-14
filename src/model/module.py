import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps 

    def _norm(self, x: torch.Tensor) -> torch.Tensor: 
        rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x / rms 

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        if dtype in [torch.float16, torch.bfloat16]:
            x = x.float()
        x = self._norm(x)
        return (self.weight * x).to(dtype)