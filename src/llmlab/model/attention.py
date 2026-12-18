from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from llmlab.config import ATTNType, ModelConfig


class Head(nn.Module):
    """One causal self-attention head mapping ``(B, T, C)`` to ``(B, T, D)``.

    ``B`` is batch size, ``T`` is sequence length, ``C`` is model width, and
    ``D`` is the head dimension.
    """

    tril: torch.Tensor

    def __init__(self, head_size: int, d_model: int, max_seq_len: int, dropout: float) -> None:
        super().__init__()
        self.head_size = head_size

        self.key = nn.Linear(d_model, head_size)
        self.value = nn.Linear(d_model, head_size)
        self.query = nn.Linear(d_model, head_size)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(max_seq_len, max_seq_len)),
        )

        self.dropout = nn.Dropout(dropout)
        self.max_seq_len = max_seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply causal self-attention to an input sequence.

        Args:
            x: Input activations with shape ``(B, T, C)``.

        Raises:
            ValueError: If ``T`` is greater than ``max_seq_len``.

        Returns:
            Attention output with shape ``(B, T, D)``.
        """
        _, T, _ = x.shape  # noqa: N806

        if T > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {T} longer than maximum allowed: {self.max_seq_len}."
            )

        k = self.key(x)
        q = self.query(x)

        wei = (q @ k.transpose(-2, -1)) * self.head_size ** (
            -0.5
        )  # (B, T, C ) @ (B, C, T) -> B, T, T
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v

        return out


class MultiHeadAttention(nn.Module):
    """Causal self-attention heads in parallel, mapping ``(B, T, C)`` to itself."""

    def __init__(self, n_head: int, d_model: int, max_seq_len: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(
                f"Model hidden dimension should be divisible by n_head. "
                f"d_model: {self.d_model}, n_head: {self.n_head}",
            )
        head_size = d_model // n_head
        self.heads = nn.ModuleList(
            [Head(head_size, d_model, max_seq_len, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_head * head_size, n_head * head_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply all causal attention heads, concatenate them, and project.

        Args:
            x: Input activations with shape ``(B, T, C)``.

        Returns:
            Projected attention output with shape ``(B, T, C)``.
        """
        head_output = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(head_output))
        return out


class FusedMultiHeadAttention(nn.Module):
    """Casual multi-headed self-attention implemented in a vectorized manner. Maps (B, T, D_model)
    to itself."""

    tril: torch.Tensor

    def __init__(self, n_head: int, d_model: int, max_seq_len: int, dropout: float) -> None:
        super().__init__()
        self.n_head = n_head
        self.d_model = d_model
        if d_model % n_head != 0:
            raise ValueError(
                f"Model hidden dimension should be divisible by n_head. "
                f"d_model: {self.d_model}, n_head: {self.n_head}",
            )
        self.head_size = d_model // n_head
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(n_head * self.head_size, n_head * self.head_size)
        self.dropout = nn.Dropout(dropout)

        self.max_seq_len = max_seq_len
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(max_seq_len, max_seq_len)),
        )

    def _reshape_and_transpose_qkv(self, projected: torch.Tensor, B: int, T: int) -> torch.Tensor:  # noqa: N803
        reshaped = projected.reshape(B, T, self.n_head, self.head_size)
        return reshaped.transpose(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply heads projection, reshape into (B, H, T, head_dim), calculate attention,
        concatenate over H to get (B, T, d_model)

        Args:
            x: Input activations with shape ``(B, T, C)``.

        Returns:
            Projected attention output with shape ``(B, T, C)``.
        """

        B, T, C = x.shape  # noqa: N806

        if C != self.d_model:
            raise ValueError(
                f"Input should have model dimension {self.d_model} in its last axis."
                f" Got instead {C}"
            )

        if T > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {T} longer than maximum allowed: {self.max_seq_len}."
            )

        qkv = self.qkv_proj(x)

        q, k, v = qkv.chunk(3, -1)

        q = self._reshape_and_transpose_qkv(q, B, T)
        k = self._reshape_and_transpose_qkv(k, B, T)
        v = self._reshape_and_transpose_qkv(v, B, T)

        wei = (q @ k.transpose(-2, -1)) * self.head_size ** (
            -0.5
        )  # (B, H, T, D) @ (B, H, D, T) -> B, H, T, T

        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        out = wei @ v

        out = out.transpose(1, 2)
        out = out.reshape(B, T, self.d_model)

        return self.dropout(self.proj(out))


def build_naive_attention(model_config: ModelConfig) -> MultiHeadAttention:
    return MultiHeadAttention(
        model_config.n_head, model_config.d_model, model_config.max_seq_len, model_config.dropout
    )


def build_fused_attention(model_config: ModelConfig) -> FusedMultiHeadAttention:
    return FusedMultiHeadAttention(
        model_config.n_head, model_config.d_model, model_config.max_seq_len, model_config.dropout
    )


ATTENTION_REGISTRY: dict[
    ATTNType,
    Callable[
        [
            ModelConfig,
        ],
        nn.Module,
    ],
] = {"naive": build_naive_attention, "fused": build_fused_attention}
