from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import ModuleList

from llmlab.config import ModelConfig
from llmlab.model.gpt import GPT

vocab_size = 12
sequence_len = 8
batch_size = 2
d_model = 16


@pytest.fixture
def input_data():
    return torch.randint(0, vocab_size, size=(batch_size, sequence_len))


@pytest.fixture
def model_config_dict():
    return {
        "d_model": d_model,
        "d_ff": d_model * 4,
        "n_head": 4,
        "n_layer": 4,
        "dropout": 0.0,
        "max_seq_len": sequence_len,
        "ffn": "placeholder",
        "vocab_size": vocab_size,
        "attention_type": "placeholder",
    }


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_gpt_output_correct(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)

    gpt = GPT(model_config)

    out, aux = gpt(input_data)

    assert out.shape == (batch_size, sequence_len, vocab_size)
    assert aux == {}


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_gpt_raises_for_too_long_input(
    ffn: str,
    attention_type: str,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)

    gpt = GPT(model_config)
    too_long_data = torch.randint(low=0, high=vocab_size, size=(batch_size, 2 * sequence_len))

    with pytest.raises(ValueError, match="Sequence longer than maximum allowed"):
        gpt(too_long_data)


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_gpt_keeps_causality(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    gpt = GPT(model_config)
    gpt.eval()

    out_a, aux = gpt(input_data)

    t = 4

    input_changed = input_data.clone()

    input_changed[:, (t + 1) :] = (input_changed[:, t + 1 :] + 1) % model_config.vocab_size
    out_b, aux = gpt(input_changed)

    torch.testing.assert_close(out_a[:, : t + 1, :], out_b[:, : t + 1, :])


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_gpt_aux_works_correctly(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    gpt = GPT(model_config)
    gpt.blocks = ModuleList(
        [
            Mock(
                spec=nn.Module,
                return_value=(
                    torch.zeros((batch_size, sequence_len, d_model)),
                    {"test_loss": 1, "other_info": 1},
                ),
            )
            for _ in range(model_config.n_layer)
        ]
    )
    gpt.eval()

    out_a, aux = gpt(input_data)

    assert aux == {
        "test_loss": 4,
        "layer_0_other_info": 1,
        "layer_1_other_info": 1,
        "layer_2_other_info": 1,
        "layer_3_other_info": 1,
    }
