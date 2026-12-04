import torch
from torch import nn
from torch.nn import functional as F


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

    def __init__(self, num_head: int, d_model: int, max_seq_len: int, dropout: float) -> None:
        super().__init__()
        if d_model % num_head != 0:
            raise ValueError(
                f"Model hidden dimension should be divisible by n_head. "
                f"d_model: {self.d_model}, n_head: {self.n_head}",
            )
        head_size = d_model // num_head
        self.heads = nn.ModuleList(
            [Head(head_size, d_model, max_seq_len, dropout) for _ in range(num_head)]
        )
        self.proj = nn.Linear(num_head * head_size, num_head * head_size)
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
