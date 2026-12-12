from collections.abc import Callable

import torch
from torch import nn
from torch.nn.functional import silu

from llmlab.config import FFNType, ModelConfig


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


def build_gelu_mlp(model_config: ModelConfig) -> GeluMLP:
    return GeluMLP(
        d_model=model_config.d_model, d_ff=model_config.d_ff, dropout=model_config.dropout
    )


def build_swiglu_mlp(model_config: ModelConfig) -> SwiGLUMLP:
    return SwiGLUMLP(
        d_model=model_config.d_model, d_ff=model_config.d_ff, dropout=model_config.dropout
    )


FFN_REGISTRY: dict[
    FFNType,
    Callable[
        [
            ModelConfig,
        ],
        nn.Module,
    ],
] = {
    "gelu_mlp": build_gelu_mlp,
    "swiglu": build_swiglu_mlp,
}
