import pytest
import torch
import torch.nn.functional as F

from llmlab.model.attention import Head, MultiHeadAttention

head_size = 4
d_model = 12
max_seq_len = 8
dropout = 0.0
num_head = d_model // head_size


@pytest.fixture
def attention_head():
    return Head(head_size, d_model, max_seq_len, dropout)


@pytest.fixture
def multihead_attention():
    return MultiHeadAttention(num_head, d_model, max_seq_len, dropout)


def test_attention_rejects_too_long_input(attention_head: Head):
    with pytest.raises(ValueError, match="longer than maximum allowed"):
        attention_head(torch.ones(size=(2, 16, 12)))


def test_attention_keeps_causality(attention_head: Head):
    attention_head.eval()
    x = torch.rand(size=(2, 8, 12))

    out_a = attention_head(x)

    t = 4

    x_changed = x.clone()

    x_changed[:, (t + 1) :, :] *= 2
    out_b = attention_head(x_changed)

    torch.testing.assert_close(out_a[:, : t + 1], out_b[:, : t + 1])


def test_multihead_attention_keeps_causality(multihead_attention: Head):
    multihead_attention.eval()
    x = torch.rand(size=(2, 8, 12))

    out_a = multihead_attention(x)

    t = 4

    x_changed = x.clone()

    x_changed[:, (t + 1) :, :] *= 2
    out_b = multihead_attention(x_changed)

    torch.testing.assert_close(out_a[:, : t + 1], out_b[:, : t + 1])


def test_attention_same_as_pytorch(attention_head):
    attention_head.eval()

    x = torch.rand(size=(2, 8, 12))

    out_ours = attention_head(x)

    k = attention_head.key(x)
    q = attention_head.query(x)
    v = attention_head.value(x)

    out_torch = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    torch.testing.assert_close(out_ours, out_torch)
