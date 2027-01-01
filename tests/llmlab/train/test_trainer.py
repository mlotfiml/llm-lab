import pytest
import torch
from torch.optim import AdamW

from llmlab.config import ModelConfig, TrainConfig
from llmlab.model.gpt import GPT
from llmlab.train.trainer import Trainer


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
        batch_size=1,
        max_steps=100,
        eval_interval=200,
        eval_iters=10,
        learning_rate=0.01,
        checkpoint_retention_count=3,
        early_stopping_patience=None,
        early_stopping_min_improvement=None,
    )


@pytest.fixture
def gpt(model_config):
    return GPT(model_config)


@pytest.fixture
def training_data(model_config, train_config):
    x = torch.randint(
        low=0,
        high=model_config.vocab_size,
        size=(train_config.batch_size, model_config.max_seq_len),
    )
    y = torch.randint(
        low=0,
        high=model_config.vocab_size,
        size=(train_config.batch_size, model_config.max_seq_len),
    )

    return x, y


@pytest.fixture
def data_loader(training_data):
    class FakeDataLoader:
        def get_batch(self, split):
            return training_data

        def state_dict(self):
            return {}

    return FakeDataLoader()


@pytest.fixture
def trainer(data_loader, train_config, gpt, tmp_path):
    optimizer = AdamW(params=gpt.parameters(), lr=train_config.learning_rate)

    trainer = Trainer(
        gpt,
        optimizer,
        data_loader,
        train_config,
        device="cpu",
        experiment_folder=tmp_path,
    )
    return trainer


@pytest.mark.slow
def test_one_batch_overfits(trainer):
    loss_0 = trainer.evaluate()
    trainer.train()
    loss_1 = trainer.evaluate()

    assert (loss_1["train"] / loss_0["train"]).item() < 0.01


def test_one_step_has_finite_loss_and_changes_params(trainer):
    before = [p.detach().clone() for p in trainer.model.parameters() if p.requires_grad]
    x, y = trainer.data_loader.get_batch("train")
    x, y = x.to(trainer.device), y.to(trainer.device)
    metrics = trainer._train_step(x, y)

    assert torch.isfinite(metrics["loss"])
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, trainer.model.parameters(), strict=True)
    )
