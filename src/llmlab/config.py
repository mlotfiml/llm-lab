from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, model_validator

from llmlab.data.prepare import CorpusMetadata

RELATIVE_FOLDER_FIELDS = {"data": ("corpus_path", "output_folder")}

FFNType = Literal["gelu_mlp", "swiglu"]

ATTNType = Literal["naive", "fused", "pytorch"]

GenerationStrategy = Literal["greedy", "sample"]


class DataConfig(BaseModel):
    corpus_path: Path  # can we have Path in a basemodel?
    output_folder: Path
    train_pct: float = Field(gt=0.0, lt=1.0)
    seq_len: int = Field(gt=0)

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        with open(path) as f:
            raw_settings = yaml.safe_load(f)

        base_dir = path.parent

        for subconfig_name, field_names in RELATIVE_FOLDER_FIELDS.items():
            for field in field_names:
                raw_settings[subconfig_name][field] = base_dir / raw_settings[subconfig_name][field]

        config = cls.model_validate(raw_settings["data"])

        return config


class ModelConfig(BaseModel):
    d_model: int = Field(gt=0)
    d_ff: int = Field(description="Hidden dimension of the feedforward network.", gt=0)
    n_head: int = Field(gt=0)
    n_layer: int = Field(gt=0)
    dropout: float = Field(ge=0.0, lt=1.0)
    max_seq_len: int = Field(gt=0)
    ffn: FFNType = Field(description="Which type of feedforward network to use. ")
    vocab_size: int = Field(gt=0)
    attention_type: ATTNType = Field(description="Which attention implementation should we use?")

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

    checkpoint_retention_count: int | None = Field(default=None, gt=0)
    early_stopping_patience: int | None = Field(default=None, gt=0)
    early_stopping_min_improvement: float | None = Field(default=None, gt=0.0)


class GenerationConfig(BaseModel):
    temperature: float | None = Field(default=None, gt=0)
    top_k: int | None = Field(default=None, gt=0)
    top_p: float | None = Field(default=None, gt=0, le=1.0)
    max_new_tokens: int = Field(gt=0)
    strategy: GenerationStrategy = Field(default="sample")


class RunConfig(BaseModel):
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    generation: GenerationConfig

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

        corpus_metadata = CorpusMetadata.from_json(
            Path(raw_settings["data"]["output_folder"]) / "metadata.json"
        )
        raw_settings["model"]["vocab_size"] = corpus_metadata.vocab_size

        config = cls.model_validate(raw_settings)

        return config

    def to_yaml(self, path: Path) -> None:
        conf_dict = self.model_dump()
        for subconfig_name, field_names in RELATIVE_FOLDER_FIELDS.items():
            for field in field_names:
                conf_dict[subconfig_name][field] = str(conf_dict[subconfig_name][field].resolve())
        with open(path, "w") as f:
            yaml.safe_dump(conf_dict, f)
