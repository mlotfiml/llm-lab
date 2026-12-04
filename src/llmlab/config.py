from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, model_validator

RELATIVE_FOLDER_FIELDS = {"data": ("corpus_path", "output_folder")}


class DataConfig(BaseModel):
    corpus_path: Path  # can we have Path in a basemodel?
    output_folder: Path
    train_pct: float = Field(gt=0.0, lt=1.0)
    seq_len: int = Field(gt=0)


class ModelConfig(BaseModel):
    d_model: int = Field(gt=0)
    n_head: int = Field(gt=0)
    n_layer: int = Field(gt=0)
    dropout: float = Field(ge=0.0, lt=1.0)
    max_seq_len: int = Field(gt=0)

    @model_validator(mode="after")
    def model_dimension_divisible_by_n_head(self) -> Self:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"Model hidden dimension should be divisible by n_head. "
                f"d_model: {self.d_model}, n_head: {self.n_head}",
            )

        return self


class TrainConfig(BaseModel):
    batch_size: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    eval_interval: int = Field(gt=0)
    eval_iters: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)


class RunConfig(BaseModel):
    data: DataConfig
    model: ModelConfig
    train: TrainConfig

    random_seed: int
    device: Literal["auto", "cpu", "cuda"] = "auto"

    @model_validator(mode="after")
    def check_seq_lens_aligned(self) -> Self:
        if self.data.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"Sampled sequence length must be <= max sequence len. "
                f"Data len: {self.data.seq_len}, model max seq len: {self.model.max_seq_len}."
            )

        return self

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        with open(path) as f:
            raw_settings = yaml.safe_load(f)

        base_dir = path.parent

        for subconfig_name, field_names in RELATIVE_FOLDER_FIELDS.items():
            for field in field_names:
                raw_settings[subconfig_name][field] = base_dir / raw_settings[subconfig_name][field]

        config = cls.model_validate(raw_settings)

        return config
