import torch
from torch import nn

from llmlab.config import ModelConfig

from .attention import ATTENTION_REGISTRY
from .ffn import FFN_REGISTRY
from .norm import LayerNorm


class Block(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.sa_heads = ATTENTION_REGISTRY[model_config.attention_type](model_config)
        self.ffwd = FFN_REGISTRY[model_config.ffn](model_config)
        self.ln1 = LayerNorm(model_config.d_model)
        self.ln2 = LayerNorm(model_config.d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        with torch.profiler.record_function("layernorm_1"):
            ln1x = self.ln1(x)
        with torch.profiler.record_function("attention"):
            x = x + self.sa_heads(ln1x)
        with torch.profiler.record_function("mlp"):
            ffwd_out, aux = self.ffwd(self.ln2(x))
        x = x + ffwd_out

        return x, aux
