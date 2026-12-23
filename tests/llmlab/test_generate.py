from math import inf

import pytest
import torch
from torch import nn

from llmlab.config import ModelConfig, TrainConfig
from llmlab.generate import generate


@pytest.fixture
def model_config():
    return ModelConfig(
        d_model=8,
        d_ff=32,
        n_head=2,
        n_layer=1,
        dropout=0.0,
        max_seq_len=4,
        ffn="gelu_mlp",
        vocab_size=8,
        attention_type="fused",
    )


@pytest.fixture
def train_config():
    return TrainConfig(
        batch_size=1, max_steps=100, eval_interval=200, eval_iters=10, learning_rate=0.01
    )


class MockGPT(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.model_config = model_config
        self.saved_inputs = []

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, dict]:
        B, T = idx.shape  # noqa: N806

        self.saved_inputs.append(idx)

        logits = torch.ones((B, T, self.model_config.vocab_size)) * -inf
        logits[:, :, 0] = 0

        return logits, {}


@pytest.fixture
def mock_gpt(model_config):
    return MockGPT(model_config)


def test_generates_requested_length(mock_gpt, model_config):
    context = torch.zeros((1, 1), dtype=torch.long)
    output = generate(
        mock_gpt, idx=context, max_new_tokens=20, max_seq_len=model_config.max_seq_len
    )

    assert output.shape == (1, 21)


def test_all_generated_tokens_are_zero(mock_gpt, model_config):
    context = torch.ones((1, 3), dtype=torch.long)
    output = generate(mock_gpt, idx=context, max_new_tokens=3, max_seq_len=model_config.max_seq_len)

    torch.testing.assert_close(
        output, torch.cat([context, torch.zeros(size=(1, 3), dtype=torch.long)], dim=1)
    )


def test_long_prompt_gets_cropped(mock_gpt, model_config):
    context = torch.arange(0, model_config.max_seq_len + 4, dtype=torch.long).reshape(
        -1, model_config.max_seq_len + 4
    )
    _ = generate(mock_gpt, idx=context, max_new_tokens=3, max_seq_len=model_config.max_seq_len)

    expected_contexts = [
        torch.cat(
            [context[:, (-model_config.max_seq_len + i) :], torch.zeros((1, i), dtype=torch.long)],
            dim=1,
        )
        for i in range(3)
    ]
    for actual, expected in zip(mock_gpt.saved_inputs, expected_contexts, strict=False):
        torch.testing.assert_close(actual, expected)
