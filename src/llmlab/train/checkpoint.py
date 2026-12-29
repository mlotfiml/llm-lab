import json
import os
import random
import shutil
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import numpy as np
import torch
from pydantic import BaseModel
from safetensors.torch import save_file

from llmlab.config import RunConfig
from llmlab.data.prepare import Split
from llmlab.model.gpt import GPT

if TYPE_CHECKING:
    from llmlab.train.trainer import Trainer

CHECKPOINT_FORMAT_VERSION = 1


def get_git_revision_hash() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()


class CheckpointFileNames(StrEnum):
    config = "config.yaml"
    git_hash = "git_sha.txt"
    checkpoints_folder = "checkpoints"
    iter_foldername = "step_{current_step}"
    temp_foldername = "temp_{current_step}_{uuid}"
    model_file = "model.safetensors"
    trainer_state = "trainer_state.pt"
    checkpoint_metadata = "metadata.json"


class CheckpointMetadata(BaseModel):
    format_version: Literal[1]
    step: int
    val_loss: float
    train_loss: float
    model_file: Path
    trainer_state: Path


def create_run_folder(
    run_config: RunConfig, run_name: str, experiments_folder: Path = Path("experiments")
) -> Path:
    current_folder = experiments_folder / run_name
    if current_folder.exists():
        if current_folder.is_file():
            raise ValueError(f"Cannot create experiment folder. It's a file: {current_folder}")
        elif current_folder.is_dir():
            pass
        else:
            # can this happen? \
            pass
    else:
        os.makedirs(current_folder)

    config_path = current_folder / CheckpointFileNames.config

    if config_path.exists():
        if not (RunConfig.from_yaml(config_path) == run_config):
            raise ValueError("Run config doesn't match existing config file.")
    else:
        run_config.to_yaml(config_path)

    git_path = current_folder / CheckpointFileNames.git_hash
    current_git_hash = get_git_revision_hash()

    if git_path.exists():
        with open(git_path) as f:
            saved_git_hash = f.read()
            if saved_git_hash != current_git_hash:
                raise ValueError("Current git hash different from saved.")
    else:
        with open(git_path, "w") as f:
            f.write(current_git_hash)

    os.makedirs(current_folder / CheckpointFileNames.checkpoints_folder, exist_ok=True)

    return current_folder


def save_checkpoint(model: GPT, trainer: Trainer, current_folder: Path, losses: dict[Split, float]):
    iter_folder = (
        current_folder
        / CheckpointFileNames.checkpoints_folder
        / CheckpointFileNames.iter_foldername.format(current_step=trainer.completed_steps)
    )
    temp_folder = (
        current_folder
        / CheckpointFileNames.checkpoints_folder
        / CheckpointFileNames.temp_foldername.format(
            current_step=trainer.completed_steps, uuid=uuid4()
        )
    )

    try:
        os.makedirs(temp_folder)

        save_file(model.state_dict(), temp_folder / CheckpointFileNames.model_file)

        trainer_state = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "optimizer_state": trainer.optimizer.state_dict(),
            "trainer_state": {
                "completed_steps": trainer.completed_steps,
                "best_val_loss": trainer.best_val_loss,
                "evaluations_without_improvement": trainer.evaluations_without_improvement,
            },
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "data_loader_state": trainer.data_loader.state_dict(),
        }

        torch.save(trainer_state, temp_folder / CheckpointFileNames.trainer_state)

        info = CheckpointMetadata.model_validate(
            {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "step": trainer.completed_steps,
                "val_loss": losses["val"],
                "train_loss": losses["train"],
                "model_file": CheckpointFileNames.model_file,
                "trainer_state": CheckpointFileNames.trainer_state,
            }
        )

        with open(temp_folder / CheckpointFileNames.checkpoint_metadata, "w") as f:
            json.dump(info.model_dump(mode="json"), f)
        temp_folder.rename(iter_folder)
    except BaseException:
        shutil.rmtree(temp_folder, ignore_errors=True)
        raise
