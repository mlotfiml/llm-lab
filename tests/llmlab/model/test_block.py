from unittest.mock import Mock

import pytest
import torch
from torch import nn

from llmlab.config import ModelConfig
from llmlab.model.block import Block
from llmlab.model.ffn import GeluMLP, SwiGLUMLP

batch_size = 2
sequence_len = 8
d_model = 16


@pytest.fixture
def input_data():
    return torch.rand((batch_size, sequence_len, d_model))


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
        "vocab_size": 12,
        "attention_type": "placeholder",
    }


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_block_output_correct(
    ffn: str, attention_type: str, input_data: torch.Tensor, model_config_dict: dict
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    block = Block(model_config)
    out, aux = block(input_data)
    assert aux == {}
    assert out.shape == input_data.shape


@pytest.mark.parametrize("ffn, ffn_class", [("gelu_mlp", GeluMLP), ("swiglu", SwiGLUMLP)])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_registry_selects_right_ffn(
    ffn: str,
    ffn_class: type[nn.Module],
    attention_type: str,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    block = Block(model_config)
    assert isinstance(block.ffwd, ffn_class)


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_residual_branch_is_identity(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    block = Block(model_config)
    block.sa_heads = Mock(spec=nn.Module, return_value=torch.zeros_like(input_data))
    block.ffwd = Mock(spec=nn.Module, return_value=(torch.zeros_like(input_data), {}))
    out, aux = block(input_data)

    torch.testing.assert_close(out, input_data)
    assert aux == {}

    block.sa_heads.assert_called_once()
    block.ffwd.assert_called_once()


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_layer_norms_passed_correctly(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    block = Block(model_config)
    block.sa_heads = Mock(spec=nn.Module, return_value=torch.zeros_like(input_data))
    block.ffwd = Mock(spec=nn.Module, return_value=(torch.zeros_like(input_data), {}))
    block.ln1 = Mock(spec=nn.Module, return_value=torch.ones_like(input_data))
    block.ln2 = Mock(spec=nn.Module, return_value=torch.ones_like(input_data) * 2)

    out, aux = block(input_data)
    block.ln1.assert_called_once()
    block.ln2.assert_called_once()

    attention_input = block.sa_heads.call_args.args[0]
    ffwd_input = block.ffwd.call_args.args[0]

    torch.testing.assert_close(attention_input, torch.ones_like(input_data))
    torch.testing.assert_close(ffwd_input, torch.ones_like(input_data) * 2)


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_aux_gets_returned_by_block(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    block = Block(model_config)
    block.ffwd = Mock(spec=nn.Module, return_value=(torch.zeros_like(input_data), {"test_loss": 1}))

    out, aux = block(input_data)

    assert aux == {"test_loss": 1}


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_block_keeps_causality(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    block = Block(model_config)
    block.eval()

    out_a, aux = block(input_data)

    t = 4

    input_changed = input_data.clone()

    input_changed[:, (t + 1) :, :] *= 2
    out_b, aux = block(input_changed)

    torch.testing.assert_close(out_a[:, : t + 1, :], out_b[:, : t + 1, :])


@pytest.mark.parametrize("ffn", ["gelu_mlp", "swiglu"])
@pytest.mark.parametrize("attention_type", ["fused", "naive"])
def test_block_gradients_finite(
    ffn: str,
    attention_type: str,
    input_data: torch.Tensor,
    model_config_dict: dict,
):
    local_config = model_config_dict.copy()
    local_config["ffn"] = ffn
    local_config["attention_type"] = attention_type
    model_config = ModelConfig.model_validate(local_config)
    block = Block(model_config)

    out, aux = block(input_data)

    out.sum().backward()

    for name, param in block.named_parameters():
        assert param.grad is not None, f"parameter {name} is None"
        assert param.grad.isfinite().all(), f"parameter {name} is infinite"
