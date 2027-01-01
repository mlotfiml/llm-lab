from math import inf
from pathlib import Path
from typing import Literal

import structlog
import torch
from torch.nn.functional import cross_entropy
from torch.optim import Optimizer

from llmlab.config import TrainConfig
from llmlab.data.data_loader import DataLoader
from llmlab.data.prepare import SPLITS, Split
from llmlab.model.gpt import GPT
from llmlab.train.checkpoint import save_checkpoint

logger = structlog.get_logger(__name__)

TrainerStateFields = Literal["completed_steps", "best_val_loss", "evaluations_without_improvement"]
TRAINER_FIELDS = {"completed_steps", "best_val_loss", "evaluations_without_improvement"}


class Trainer:
    def __init__(
        self,
        model: GPT,
        optimizer: Optimizer,
        data_loader: DataLoader,
        train_config: TrainConfig,
        device: str | torch.device,
        experiment_folder: Path,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.data_loader = data_loader
        self.train_config = train_config
        self.device = device
        self.experiment_folder = experiment_folder

        self._completed_steps: int = 0
        self._best_val_loss: float | None = None
        self._evaluations_without_improvement = -1

    @property
    def completed_steps(self):
        return self._completed_steps

    @property
    def best_val_loss(self):
        if self._best_val_loss is not None:
            return self._best_val_loss
        else:
            return inf

    def load_state_dict(self, state_dict: dict[TrainerStateFields, float | int]) -> None:
        missing_fields = TRAINER_FIELDS - state_dict.keys()
        if missing_fields:
            logger.error("incomplete_trainer_state", missing=missing_fields)
            raise ValueError(f"Incomplete state dict. Missing fields {missing_fields}.")

        self._completed_steps = int(state_dict["completed_steps"])
        self._best_val_loss = state_dict["best_val_loss"]
        self._evaluations_without_improvement = state_dict["evaluations_without_improvement"]

    def state_dict(self) -> dict[TrainerStateFields, float | int]:
        return {
            "completed_steps": self.completed_steps,
            "best_val_loss": self.best_val_loss,
            "evaluations_without_improvement": self._evaluations_without_improvement,
        }

    def _compute_loss(
        self, logits: torch.Tensor, targets: torch.Tensor, aux: dict
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size, seq_len, vocab_size = logits.shape

        if targets.shape != (batch_size, seq_len):
            raise ValueError(
                f"Targets and logits are not the correct shape. logits shape: "
                f"{logits.shape}, targets shape: {targets.shape}"
            )

        loss = cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))

        metrics = {
            loss_name: loss_value
            for loss_name, loss_value in aux.items()
            if loss_name.endswith("_loss")
        }
        aux_loss = sum([loss_value for loss_value in metrics.values()])

        metrics["crossentropy_loss"] = loss
        metrics["loss"] = loss + aux_loss
        metrics = {loss_name: loss_value.detach() for loss_name, loss_value in metrics.items()}

        return loss + aux_loss, metrics

    def _train_step(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        logits, aux = self.model(x)
        loss, metrics = self._compute_loss(logits, y, aux=aux)

        self.optimizer.zero_grad()

        loss.backward()
        self.optimizer.step()
        return metrics

    @torch.no_grad
    def evaluate(self) -> dict[Split, torch.Tensor]:
        out = {}
        was_training = self.model.training

        self.model.eval()
        for split in SPLITS:
            losses = torch.zeros(self.train_config.eval_iters)
            for k in range(self.train_config.eval_iters):
                x, y = self.data_loader.get_batch(split)
                x, y = x.to(self.device), y.to(self.device)
                logits, aux = self.model(x)
                loss, metrics = self._compute_loss(logits, targets=y, aux=aux)
                losses[k] = loss.item()

            out[split] = losses.mean()

        self.model.train(was_training)

        return out

    def train(self) -> None:
        self.model.train()
        for _ in range(self.completed_steps, self.train_config.max_steps):
            xb, yb = self.data_loader.get_batch("train")
            xb, yb = xb.to(self.device), yb.to(self.device)
            self._train_step(xb, yb)
            self._completed_steps += 1

            if self._completed_steps % self.train_config.eval_interval == 0:
                losses = self.evaluate()
                if losses["val"].item() < self.best_val_loss:
                    self._best_val_loss = losses["val"].item()
                logger.info("training_evaluation", step=self.completed_steps, **losses)

                float_losses: dict[Split, float] = {
                    split: loss_tensor.item() for split, loss_tensor in losses.items()
                }
                save_checkpoint(
                    self.model, self, current_folder=self.experiment_folder, losses=float_losses
                )
