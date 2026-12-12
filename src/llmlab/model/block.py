import torch
from torch import nn

from llmlab.config import ModelConfig

from .attention import MultiHeadAttention
from .ffn import FFN_REGISTRY
from .norm import LayerNorm


class Block(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.sa_heads = MultiHeadAttention(
            n_head=model_config.n_head,
            d_model=model_config.d_model,
            max_seq_len=model_config.max_seq_len,
            dropout=model_config.dropout,
        )
        self.ffwd = FFN_REGISTRY[model_config.ffn](model_config)
        self.ln1 = LayerNorm(model_config.d_model)
        self.ln2 = LayerNorm(model_config.d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        x = x + self.sa_heads(self.ln1(x))
        ffwd_out, aux = self.ffwd(self.ln2(x))
        x = x + ffwd_out

        return x, aux
