import torch
from torch import nn

from llmlab.config import ModelConfig
from llmlab.model.block import Block
from llmlab.model.norm import LayerNorm


class GPT(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(model_config.vocab_size, model_config.d_model)
        self.position_embedding_table = nn.Embedding(model_config.max_seq_len, model_config.d_model)
        self.blocks = nn.ModuleList([Block(model_config) for _ in range(model_config.n_layer)])
        self.ln_f = LayerNorm(model_config.d_model)
        self.lm_head = nn.Linear(model_config.d_model, model_config.vocab_size)
        # better init, not covered in the original GPT video, but important, will cover
        # in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T = idx.shape  # noqa: N806

        if T > self.position_embedding_table.num_embeddings:
            raise (
                ValueError(
                    f"Sequence longer than maximum allowed. Sequence length: {T},"
                    f"maximum allowed: {self.position_embedding_table.num_embeddings}"
                )
            )

        with torch.profiler.record_function("embedding"):
            tok_emb = self.token_embedding_table(idx)  # (B, T, C)
            pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)

        x = tok_emb + pos_emb  # (B, T, C)
        x, aux = self._blocks_forward(x)

        with torch.profiler.record_function("layernorm+lm_head"):
            x = self.ln_f(x)
            logits = self.lm_head(x)  # (B, T, vocab_size)

        return logits, aux

    def _blocks_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        aux = {}
        for i, block in enumerate(self.blocks):
            with torch.profiler.record_function(f"transformer_block_{i}"):
                x, temp_aux = block(x)
                loss_keys = [k for k in temp_aux.keys() if k.endswith("_loss")]
                other_keys = [k for k in temp_aux.keys() if k not in loss_keys]
                for k in loss_keys:
                    value = aux.get(k, 0) + temp_aux[k]
                    aux[k] = value

                for k in other_keys:
                    aux[f"layer_{i}_{k}"] = temp_aux[k]

        return x, aux
