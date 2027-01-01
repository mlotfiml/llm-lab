from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from llmlab.config import DataConfig, GenerationConfig, ModelConfig, RunConfig, TrainConfig
from llmlab.data.prepare import CorpusMetadata


def _valid_settings() -> dict[str, Any]:
    """Return a minimally valid run configuration as YAML-compatible data."""
    return {
        "data": {
            "corpus_path": "../data/input.txt",
            "output_folder": "../prepared/tiny",
            "train_pct": 0.9,
            "seq_len": 32,
        },
        "model": {
            "d_model": 64,
            "d_ff": 256,
            "n_head": 4,
            "n_layer": 2,
            "dropout": 0.1,
            "max_seq_len": 64,
            "ffn": "gelu_mlp",
            "attention_type": "fused",
            "vocab_size": 12,
        },
        "train": {
            "batch_size": 8,
            "max_steps": 100,
            "eval_interval": 50,
            "eval_iters": 5,
            "learning_rate": 1e-3,
            "checkpoint_retention_count": 3,
            "early_stopping_patience": None,
            "early_stopping_min_improvement": None,
        },
        "generation": {
            "strategy": "sample",
            "temperature": 1.0,
            "top_k": None,
            "top_p": None,
            "max_new_tokens": 16,
        },
        "random_seed": 123,
    }


def test_model_config_rejects_dimension_not_divisible_by_head_count() -> None:
    """Attention heads must divide the model width evenly."""
    with pytest.raises(ValidationError, match="divisible"):
        ModelConfig(
            d_model=65,
            d_ff=256,
            n_head=4,
            n_layer=2,
            dropout=0.1,
            max_seq_len=64,
            ffn="gelu_mlp",
            attention_type="fused",
            vocab_size=12,
        )


def test_train_config_checkpoint_settings_default_to_none() -> None:
    """Checkpoint retention and early stopping are opt-in training settings."""
    config = TrainConfig(
        batch_size=8,
        max_steps=100,
        eval_interval=50,
        eval_iters=5,
        learning_rate=1e-3,
    )

    assert config.checkpoint_retention_count is None
    assert config.early_stopping_patience is None
    assert config.early_stopping_min_improvement is None


def test_run_config_rejects_sequence_longer_than_model_capacity() -> None:
    """The loader sequence length cannot exceed learned-position capacity."""
    with pytest.raises(ValidationError, match="Sampled sequence length"):
        RunConfig(
            data=DataConfig(
                corpus_path=Path("data/input.txt"),
                output_folder=Path("data/prepared"),
                train_pct=0.9,
                seq_len=65,
            ),
            model=ModelConfig(
                d_model=64,
                d_ff=256,
                n_head=4,
                n_layer=2,
                dropout=0.1,
                max_seq_len=64,
                ffn="gelu_mlp",
                attention_type="fused",
                vocab_size=12,
            ),
            train=TrainConfig(
                batch_size=8,
                max_steps=100,
                eval_interval=50,
                eval_iters=5,
                learning_rate=1e-3,
                checkpoint_retention_count=3,
                early_stopping_patience=None,
                early_stopping_min_improvement=None,
            ),
            generation=GenerationConfig(max_new_tokens=16),
            random_seed=123,
        )


def test_from_yaml_resolves_data_paths_relative_to_config_file(tmp_path: Path) -> None:
    """Relative data paths are anchored to the directory containing the YAML file."""
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(_valid_settings()), encoding="utf-8")
    output_folder = tmp_path / "prepared" / "tiny"
    output_folder.mkdir(parents=True)
    CorpusMetadata(
        train_token_count=100,
        val_token_count=10,
        token_id_dtype="uint16",
        train_file="train.bin",
        val_file="val.bin",
        tokenizer_file="tokenizer.json",
        vocab_size=17,
    ).to_json(output_folder / "metadata.json")

    config = RunConfig.from_yaml(config_path)

    assert config.data.corpus_path.resolve() == tmp_path / "data" / "input.txt"
    assert config.data.output_folder.resolve() == tmp_path / "prepared" / "tiny"
    assert config.model.vocab_size == 17
