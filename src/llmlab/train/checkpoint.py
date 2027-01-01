from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import numpy as np
import structlog
import torch
from pydantic import BaseModel, ValidationError
from safetensors.torch import load_file, save_file

from llmlab.config import RunConfig
from llmlab.data.prepare import Split
from llmlab.model.gpt import GPT

if TYPE_CHECKING:
    from llmlab.train.trainer import Trainer

CHECKPOINT_FORMAT_VERSION = 1

logger = structlog.get_logger(__name__)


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
    trainer_state = _build_trainer_state(trainer)
    info = _build_checkpoint_metadata(trainer, losses)

    try:
        os.makedirs(temp_folder)

        save_file(model.state_dict(), temp_folder / CheckpointFileNames.model_file)

        torch.save(trainer_state, temp_folder / CheckpointFileNames.trainer_state)

        with open(temp_folder / CheckpointFileNames.checkpoint_metadata, "w") as f:
            json.dump(info.model_dump(mode="json"), f, indent=2)
        temp_folder.rename(iter_folder)
        logger.info(
            "checkpoint_saved",
            checkpoint_folder=str(iter_folder),
            step=info.step,
            val_loss=info.val_loss,
            train_loss=info.train_loss,
        )
    except BaseException as error:
        logger.exception(
            "checkpoint_save_failed",
            temporary_folder=str(temp_folder),
            checkpoint_folder=str(iter_folder),
            step=trainer.completed_steps,
            error_type=type(error).__name__,
        )
        shutil.rmtree(temp_folder, ignore_errors=True)
        raise


def load_checkpoint(checkpoint_folder: Path, model: GPT, trainer: Trainer):
    try:
        with open(checkpoint_folder / CheckpointFileNames.checkpoint_metadata) as f:
            raw_info = json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        logger.exception(
            "checkpoint_metadata_read_failed",
            checkpoint_folder=str(checkpoint_folder),
            metadata_path=str(checkpoint_folder / CheckpointFileNames.checkpoint_metadata),
            error_type=type(error).__name__,
        )
        raise

    try:
        metadata = CheckpointMetadata.model_validate(raw_info)
        logger.info(
            "checkpoint_metadata_validated",
            checkpoint_folder=str(checkpoint_folder),
            step=metadata.step,
            format_version=metadata.format_version,
            val_loss=metadata.val_loss,
            train_loss=metadata.train_loss,
        )
    except ValidationError as error:
        logger.exception(
            "checkpoint_metadata_invalid",
            checkpoint_folder=str(checkpoint_folder),
            error_type=type(error).__name__,
        )
        raise

    try:
        model_weights = load_file(checkpoint_folder / metadata.model_file)
    except Exception as error:
        logger.exception(
            "checkpoint_model_weights_load_failed",
            checkpoint_folder=str(checkpoint_folder),
            model_path=str(checkpoint_folder / metadata.model_file),
            error_type=type(error).__name__,
        )
        raise

    try:
        trainer_state = torch.load(
            checkpoint_folder / metadata.trainer_state,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as error:
        logger.exception(
            "checkpoint_trainer_state_load_failed",
            checkpoint_folder=str(checkpoint_folder),
            trainer_state_path=str(checkpoint_folder / metadata.trainer_state),
            error_type=type(error).__name__,
        )
        raise

    model.load_state_dict(model_weights)

    trainer.optimizer.load_state_dict(trainer_state["optimizer_state"])

    trainer.load_state_dict(trainer_state["trainer_state"])

    trainer.data_loader.load_state_dict(trainer_state["data_loader_state"])

    rng_state = trainer_state["rng_state"]
    random.setstate(rng_state["python"])
    _restore_numpy_rng_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"])

    if rng_state["torch_cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint requires CUDA RNG state.")
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])

    logger.info(
        "checkpoint_loaded",
        checkpoint_folder=str(checkpoint_folder),
        step=metadata.step,
        val_loss=metadata.val_loss,
        train_loss=metadata.train_loss,
    )


def _build_checkpoint_metadata(trainer: Trainer, losses: dict[Split, float]) -> CheckpointMetadata:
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
    return info


def _build_trainer_state(trainer: Trainer) -> dict[str, Any]:
    trainer_state = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "optimizer_state": trainer.optimizer.state_dict(),
        "trainer_state": trainer.state_dict(),
        "rng_state": {
            "python": random.getstate(),
            "numpy": _serialize_numpy_rng_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "data_loader_state": trainer.data_loader.state_dict(),
    }
    return trainer_state


def _serialize_numpy_rng_state() -> dict[str, str | int | float | torch.Tensor]:
    bit_generator, keys, position, has_gauss, cached_gaussian = np.random.get_state()

    return {
        "bit_generator": bit_generator,
        "keys": torch.from_numpy(keys.copy()),
        "position": position,
        "has_gauss": has_gauss,
        "cached_gaussian": cached_gaussian,
    }


def _restore_numpy_rng_state(state: dict[str, str | int | float | torch.Tensor]) -> None:
    keys = state["keys"]
    if not isinstance(keys, torch.Tensor):
        raise TypeError("NumPy RNG state 'keys' must be a torch.Tensor.")

    np.random.set_state(
        (
            str(state["bit_generator"]),
            keys.cpu().numpy(),
            int(state["position"]),
            int(state["has_gauss"]),
            float(state["cached_gaussian"]),
        )
    )
