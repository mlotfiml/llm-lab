import pytest
import torch
from torch.nn import LayerNorm as TorchLayerNorm

from llmlab.model.norm import LayerNorm

dim = 8


@pytest.fixture
def layer_norm():
    return LayerNorm(8)


@pytest.mark.parametrize("override_params,", [(True,), (False,)])
def test_layer_norm_equivalent_to_torch(layer_norm: LayerNorm, override_params: bool):
    torch_norm_layer = TorchLayerNorm(dim, eps=1e-5)
    x = torch.rand((2, 4, 8))  # B, T, C
    if override_params:
        override_gamma = torch.rand(dim)
        override_beta = torch.rand(dim)
        with torch.no_grad():
            torch_norm_layer.weight.copy_(override_gamma)
            layer_norm.gamma.copy_(override_gamma)

            torch_norm_layer.bias.copy_(override_beta)
            layer_norm.beta.copy_(override_beta)

    out_ours = layer_norm(x)

    out_torch = torch_norm_layer(x)

    torch.testing.assert_close(out_ours, out_torch)
