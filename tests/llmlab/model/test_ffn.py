import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llmlab.model.ffn import GeluMLP, SwiGLUMLP

d_model = 32
batch_size = 2
seq_len = 4


@pytest.fixture()
def input_data():
    return torch.rand((batch_size, seq_len, d_model))


@pytest.mark.parametrize(("module_class", "d_ff"), [(GeluMLP, 128), (SwiGLUMLP, 96)])
def test_modules_return_same_size_and_empty_dict(
    module_class: type[nn.Module], d_ff: int, input_data: torch.Tensor
):
    module = module_class(d_model=d_model, d_ff=d_ff, dropout=0.1)
    out, aux = module(input_data)

    assert out.shape == input_data.shape
    assert aux == {}


def test_gelu_behavior_is_correct(input_data: torch.Tensor):
    module = GeluMLP(d_model=d_model, d_ff=128, dropout=0.1)

    module.eval()

    out_module, aux = module(input_data)

    module_layers = list(module.net.children())

    assert isinstance(module_layers[0], nn.Linear)
    assert isinstance(module_layers[1], nn.GELU)
    assert isinstance(module_layers[2], nn.Linear)
    assert isinstance(module_layers[3], nn.Dropout)

    out_manual = module_layers[0](input_data)
    out_manual = module_layers[1](out_manual)
    out_manual = module_layers[2](out_manual)
    out_manual = module_layers[3](out_manual)

    torch.testing.assert_close(out_module, out_manual)


def test_swiglu_behavior_is_correct(input_data: torch.Tensor):
    module = SwiGLUMLP(d_model=d_model, d_ff=96, dropout=0.1)

    module.eval()

    out_module, aux = module(input_data)

    weights = F.silu(module.gate(input_data))
    values = module.value(input_data)
    down = module.down(weights * values)

    torch.testing.assert_close(out_module, down)


@pytest.mark.parametrize(("module_class", "d_ff"), [(GeluMLP, 128), (SwiGLUMLP, 96)])
def test_modules_have_finite_gradients(
    module_class: type[nn.Module], d_ff: int, input_data: torch.Tensor
):
    module = module_class(d_model=d_model, d_ff=d_ff, dropout=0.1)
    out, aux = module(input_data)

    out.sum().backward()

    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(parameter.grad).all(), f"{name} has non-finite gradients"
