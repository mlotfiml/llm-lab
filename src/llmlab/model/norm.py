import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Centralizes the input tensor by deducting its mean, then scales it by the
        sqrt(variance + eps).

        Args:
            x: tensor to normalize

        Returns:
            scaled tensor
        """
        if x.shape[-1] != self.gamma.shape[-1]:
            raise ValueError("Layer dimension must match input dimension.")

        stats_x = x.float()
        x_mean = stats_x.mean(-1, keepdim=True)
        x_var = stats_x.var(-1, keepdim=True, unbiased=False)

        x_norm = (stats_x - x_mean) / torch.sqrt(x_var + self.eps)
        out = self.gamma * x_norm + self.beta

        return out.to(dtype=x.dtype)
