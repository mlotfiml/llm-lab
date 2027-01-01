"""Train from a YAML config or resume a checkpointed run."""

import argparse
from pathlib import Path

import structlog
import torch

from llmlab.config import DataConfig, RunConfig
from llmlab.data.char_tokenizer import CharacterTokenizer
from llmlab.data.data_loader import DataLoader
from llmlab.data.prepare import prepare_data
from llmlab.generate import generate
from llmlab.model.gpt import GPT
from llmlab.train.checkpoint import CheckpointFileNames, create_run_folder, load_checkpoint
from llmlab.train.optim import build_optimizer
from llmlab.train.trainer import Trainer

logger = structlog.get_logger(__name__)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="YAML config for a new run.")
    source.add_argument("--resume", type=Path, help="Checkpoint directory to resume.")
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        help="Total optimizer-step target. Overrides the config value.",
    )
    parser.add_argument(
        "--run-name",
        help="Name for a new experiment. Required with --config; invalid with --resume.",
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("experiments"),
        help="Parent directory for new experiment folders.",
    )
    return parser.parse_args()


def _get_run_folder(checkpoint_folder: Path) -> Path:
    checkpoint_folder = checkpoint_folder.resolve()
    if not checkpoint_folder.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {checkpoint_folder}")
    if checkpoint_folder.parent.name != CheckpointFileNames.checkpoints_folder:
        raise ValueError(
            "Checkpoint directory must be directly inside a 'checkpoints' directory: "
            f"{checkpoint_folder}"
        )

    run_folder = checkpoint_folder.parent.parent
    config_path = run_folder / CheckpointFileNames.config
    if not config_path.is_file():
        raise ValueError(f"Run config is missing: {config_path}")
    return run_folder


def _apply_max_steps_override(run_config: RunConfig, max_steps: int | None) -> RunConfig:
    if max_steps is None:
        return run_config

    previous_max_steps = run_config.train.max_steps
    run_config.train = run_config.train.model_copy(update={"max_steps": max_steps})
    logger.info(
        "max_steps_overridden",
        previous_max_steps=previous_max_steps,
        max_steps=max_steps,
    )
    return run_config


def main() -> None:
    args = parse_args()

    if args.config is not None:
        if args.run_name is None:
            raise ValueError("--run-name is required when starting from --config.")

        config_file = args.config.resolve()
        data_config = DataConfig.from_yaml(config_file)
        metadata_path, _ = prepare_data(
            corpus_path=str(data_config.corpus_path),
            train_pct=data_config.train_pct,
            output_folder=data_config.output_folder,
        )
        run_config = RunConfig.from_yaml(config_file)
        run_config = _apply_max_steps_override(run_config, args.max_steps)
        run_folder = create_run_folder(
            run_config,
            args.run_name,
            experiments_folder=args.experiments_dir,
        )
        checkpoint_folder = None
        logger.info(
            "training_run_started",
            run_folder=str(run_folder),
            config_path=str(config_file),
        )
    else:
        if args.run_name is not None:
            raise ValueError("--run-name cannot be used with --resume.")

        checkpoint_folder = args.resume.resolve()
        run_folder = _get_run_folder(checkpoint_folder)
        run_config = RunConfig.from_yaml(run_folder / CheckpointFileNames.config)
        run_config = _apply_max_steps_override(run_config, args.max_steps)
        metadata_path = run_config.data.output_folder / "metadata.json"
        if not metadata_path.is_file():
            raise ValueError(f"Prepared-data metadata is missing: {metadata_path}")
        logger.info(
            "training_run_resuming",
            run_folder=str(run_folder),
            checkpoint_folder=str(checkpoint_folder),
        )

    data_loader = DataLoader(
        metadata_path,
        batch_size=run_config.train.batch_size,
        block_size=run_config.data.seq_len,
        seed=run_config.random_seed,
    )
    if run_config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(run_config.device)
    logger.info("device_selected", device=str(device))

    model = GPT(run_config.model).to(device)
    optimizer = build_optimizer(model, run_config.train)
    trainer = Trainer(
        model,
        optimizer,
        data_loader,
        run_config.train,
        device,
        experiment_folder=run_folder,
    )

    if checkpoint_folder is not None:
        load_checkpoint(checkpoint_folder, model, trainer)
        if trainer.completed_steps >= run_config.train.max_steps:
            raise ValueError(
                "The target max_steps must exceed the checkpoint's completed steps: "
                f"max_steps={run_config.train.max_steps}, "
                f"completed_steps={trainer.completed_steps}."
            )

    logger.info("training_started", starting_step=trainer.completed_steps)
    trainer.train()
    logger.info("training_finished", completed_steps=trainer.completed_steps)

    tokenizer = CharacterTokenizer.from_json(metadata_path.parent / "tokenizer.json")
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    output = generate(
        model=model,
        idx=context,
        generation_config=run_config.generation,
        max_seq_len=run_config.model.max_seq_len,
    )
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
