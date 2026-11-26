from pathlib import Path

import numpy as np
import pytest
import torch

from llmlab.data.data_loader import DataLoader
from llmlab.data.prepare import CorpusMetadata


def _write_prepared_dataset(
    output_folder: Path, train_tokens: list[int], val_tokens: list[int]
) -> Path:
    """Create a minimal uint16 prepared dataset and return its metadata path."""
    train_file = output_folder / "train.bin"
    val_file = output_folder / "val.bin"
    np.asarray(train_tokens, dtype=np.uint16).tofile(train_file)
    np.asarray(val_tokens, dtype=np.uint16).tofile(val_file)

    metadata_path = output_folder / "metadata.json"
    CorpusMetadata(
        train_token_count=len(train_tokens),
        val_token_count=len(val_tokens),
        token_id_dtype="uint16",
        train_file=train_file.name,
        val_file=val_file.name,
        tokenizer_file="tokenizer.json",
        vocab_size=64,
    ).to_json(metadata_path)
    return metadata_path


@pytest.fixture
def metadata_path(tmp_path: Path) -> Path:
    return _write_prepared_dataset(
        tmp_path,
        train_tokens=list(range(32)),
        val_tokens=list(range(32, 64)),
    )


def test_same_seed_produces_same_train_batch(metadata_path: Path) -> None:
    """Independent loaders with the same seed sample identical train batches."""
    first = DataLoader(metadata_path, batch_size=3, block_size=4, seed=123)
    second = DataLoader(metadata_path, batch_size=3, block_size=4, seed=123)

    first_x, first_y = first.get_batch("train")
    second_x, second_y = second.get_batch("train")

    assert first_x.shape == first_y.shape == (3, 4)
    assert first_x.dtype == first_y.dtype == torch.long
    assert torch.equal(first_y[:, :-1], first_x[:, 1:])
    assert torch.equal(first_x, second_x)
    assert torch.equal(first_y, second_y)


def test_train_sampling_does_not_advance_validation_generator(metadata_path: Path) -> None:
    """Train and validation sampling use independent random-number streams."""
    loader = DataLoader(metadata_path, batch_size=3, block_size=4, seed=123)
    baseline = DataLoader(metadata_path, batch_size=3, block_size=4, seed=123)

    loader.get_batch("train")
    val_x, val_y = loader.get_batch("val")
    expected_x, expected_y = baseline.get_batch("val")

    assert torch.equal(val_x, expected_x)
    assert torch.equal(val_y, expected_y)


def test_restoring_loader_state_reproduces_next_batch(metadata_path: Path) -> None:
    """Restoring generator state makes the next sampled batch repeat exactly."""
    loader = DataLoader(metadata_path, batch_size=3, block_size=4, seed=123)
    state = loader.state_dict()

    expected_x, expected_y = loader.get_batch("train")
    loader.load_state_dict(state)
    actual_x, actual_y = loader.get_batch("train")

    assert torch.equal(actual_x, expected_x)
    assert torch.equal(actual_y, expected_y)


def test_loader_rejects_split_without_target_token(tmp_path: Path) -> None:
    """Each split needs one additional token to construct shifted targets."""
    metadata_path = _write_prepared_dataset(
        tmp_path,
        train_tokens=list(range(5)),
        val_tokens=list(range(4)),
    )

    with pytest.raises(ValueError, match="val split"):
        DataLoader(metadata_path, batch_size=1, block_size=4, seed=123)


def test_loader_rejects_file_with_mismatched_metadata_count(metadata_path: Path) -> None:
    """Metadata token counts must agree with the corresponding binary file."""
    metadata = CorpusMetadata.from_json(metadata_path)
    metadata.train_token_count += 1
    metadata.to_json(metadata_path)

    with pytest.raises(ValueError, match="train split token count does not match metadata"):
        DataLoader(metadata_path, batch_size=3, block_size=4, seed=123)
