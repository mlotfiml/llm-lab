from pathlib import Path

import numpy as np
import torch
from jaxtyping import Int64

from llmlab.data.prepare import PRECISION_TO_DTYPE_NAME, SPLITS, CorpusMetadata, Split

DTYPE_TO_PRECISION = {dtype: precision for precision, dtype in PRECISION_TO_DTYPE_NAME.items()}


class DataLoader:
    def __init__(self, metadata_path: Path, batch_size: int, block_size: int, seed: int) -> None:
        self.batch_size = batch_size
        self.block_size = block_size
        self.data_folder = metadata_path.parent
        self.metadata = CorpusMetadata.from_json(metadata_path)

        self.datasets = self._load_data()

        self.generators: dict[Split, torch.Generator] = {
            subset: torch.Generator(device="cpu").manual_seed(seed + i)
            for i, subset in enumerate(SPLITS)
        }

    def _load_data(self) -> dict[Split, np.ndarray]:
        required_precision = DTYPE_TO_PRECISION[self.metadata.token_id_dtype]

        datasets: dict[Split, np.ndarray] = {}

        for subset in SPLITS:
            data_path = self.data_folder / self.metadata.file_for(subset)

            data = np.memmap(data_path, required_precision, mode="r")

            expected_token_count = self.metadata.token_count_for(subset)
            if len(data) != expected_token_count:
                raise ValueError(
                    f"{subset} split token count does not match metadata: "
                    f"metadata={expected_token_count}, file={len(data)}."
                )

            if len(data) <= self.block_size:
                raise ValueError(
                    f"{subset} split must contain at least block_size + 1 tokens; "
                    f"got {len(data)} tokens with block_size={self.block_size}."
                )

            datasets[subset] = data

        return datasets

    def get_batch(
        self,
        split: Split,
    ) -> tuple[Int64[torch.Tensor, "batch time"], Int64[torch.Tensor, "batch time"]]:  # noqa: F722
        data = self.datasets[split]

        generator = self.generators[split]
        ix = torch.randint(0, len(data) - self.block_size, (self.batch_size,), generator=generator)

        x = torch.stack([torch.tensor(data[i : i + self.block_size], dtype=torch.long) for i in ix])
        y = torch.stack(
            [torch.tensor(data[(i + 1) : (i + self.block_size + 1)], dtype=torch.long) for i in ix]
        )

        return x, y

    def state_dict(self) -> dict[Split, torch.Tensor]:
        return {subset: gen.get_state() for subset, gen in self.generators.items()}

    def load_state_dict(self, state: dict[Split, torch.Tensor]) -> None:
        if state.keys() != self.generators.keys():
            raise ValueError("The state dict contains keys that are not in generators.")

        for subset, gen_state in state.items():
            self.generators[subset].set_state(gen_state)
