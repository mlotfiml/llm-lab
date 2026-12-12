from torch import nn
from torch.optim import AdamW

from llmlab.config import TrainConfig


def build_optimizer(model: nn.Module, train_config: TrainConfig) -> AdamW:
    return AdamW(params=model.parameters(), lr=train_config.learning_rate)
