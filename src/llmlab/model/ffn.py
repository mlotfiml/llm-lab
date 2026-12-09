import torch
from torch import nn
from torch.nn.functional import silu


class GeluMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        return self.net(x), {}


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()

        self.gate = nn.Linear(d_model, d_ff)
        self.value = nn.Linear(d_model, d_ff)
        self.down = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        weights = silu(self.gate(x))
        values = self.value(x)

        down = self.down(weights * values)
        return self.dropout(down), {}
