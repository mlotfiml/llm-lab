from math import inf
from unittest.mock import Mock

import pytest
import torch
from torch import nn

import llmlab.generate as generate_module
from llmlab.config import GenerationConfig, GenerationStrategy, ModelConfig, TrainConfig
from llmlab.generate import apply_top_k_filtering, apply_top_p_filtering, generate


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


def generation_config(
    temperature=None,
    top_k=None,
    top_p=None,
    max_new_tokens=10,
    strategy: GenerationStrategy = "greedy",
):
    return GenerationConfig(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        strategy=strategy,
    )


@pytest.fixture
def train_config():
    return TrainConfig(
        batch_size=1,
        max_steps=100,
        eval_interval=200,
        eval_iters=10,
        learning_rate=0.01,
        checkpoint_retention_count=3,
        early_stopping_patience=None,
        early_stopping_min_improvement=None,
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
        mock_gpt,
        idx=context,
        generation_config=generation_config(max_new_tokens=20),
        max_seq_len=model_config.max_seq_len,
    )

    assert output.shape == (1, 21)


def test_all_generated_tokens_are_zero(mock_gpt, model_config):
    context = torch.ones((1, 3), dtype=torch.long)
    config = generation_config(max_new_tokens=3)
    output = generate(
        mock_gpt, idx=context, generation_config=config, max_seq_len=model_config.max_seq_len
    )

    torch.testing.assert_close(
        output, torch.cat([context, torch.zeros(size=(1, 3), dtype=torch.long)], dim=1)
    )


def test_long_prompt_gets_cropped(mock_gpt, model_config):
    context = torch.arange(0, model_config.max_seq_len + 4, dtype=torch.long).reshape(
        -1, model_config.max_seq_len + 4
    )
    config = generation_config(max_new_tokens=3)
    _ = generate(
        mock_gpt, idx=context, generation_config=config, max_seq_len=model_config.max_seq_len
    )

    expected_contexts = [
        torch.cat(
            [context[:, (-model_config.max_seq_len + i) :], torch.zeros((1, i), dtype=torch.long)],
            dim=1,
        )
        for i in range(3)
    ]
    for actual, expected in zip(mock_gpt.saved_inputs, expected_contexts, strict=False):
        torch.testing.assert_close(actual, expected)


def test_top_k_filtering_keeps_k_logits():
    logits = torch.Tensor([[3, 2, 1], [1, 6, 4]])

    filtered_logits = apply_top_k_filtering(2, logits)

    expected = torch.Tensor([[3, 2, -torch.inf], [-torch.inf, 6, 4]])

    torch.testing.assert_close(filtered_logits, expected)


@pytest.mark.parametrize(
    "top_p,logits,expected",
    [
        (0.9, [[0.91, 0.049, 0.05]], [[False, True, True]]),
        (0.9, [[0.45, 0.45, 0.1]], [[False, False, True]]),
    ],
)
def test_top_p_filtering_keeps_distribution_just_above_p(top_p, logits, expected):
    logits_tensor = torch.log(torch.Tensor(logits))
    mask = torch.tensor(expected, dtype=torch.bool)

    expected_tensor = torch.masked_fill(logits_tensor, mask=mask, value=-torch.inf)

    actual = apply_top_p_filtering(top_p, logits_tensor)

    print(actual)
    torch.testing.assert_close(actual, expected_tensor)


@pytest.mark.parametrize("strategy", ["greedy", "sample"])
def test_greedy_vs_sample_strategy_calls(monkeypatch, strategy, mock_gpt):
    greedy_mock = Mock(return_value=torch.zeros((1, 1), dtype=torch.long))
    sample_mock = Mock(return_value=torch.zeros((1, 1), dtype=torch.long))

    monkeypatch.setattr(generate_module, "greedy", greedy_mock)
    monkeypatch.setattr(generate_module, "sample", sample_mock)

    config = generation_config(strategy=strategy)
    generate_module.generate(
        mock_gpt,
        idx=torch.tensor(
            [
                [
                    1,
                ]
            ],
            dtype=torch.long,
        ),
        generation_config=config,
        max_seq_len=3,
    )

    if strategy == "greedy":
        greedy_mock.assert_called()
        assert greedy_mock.call_count == config.max_new_tokens
        sample_mock.assert_not_called()
    elif strategy == "sample":
        sample_mock.assert_called()
        assert sample_mock.call_count == config.max_new_tokens
        greedy_mock.assert_not_called()
    else:
        raise ValueError("Unknown strategy.")
