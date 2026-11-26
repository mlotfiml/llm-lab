from pathlib import Path

import numpy as np
import pytest

from llmlab.data.prepare import (
    CorpusMetadata,
    TokenIdPrecision,
    _get_required_precision,
    _save_tokenized_to_file,
)


@pytest.mark.parametrize(
    ("vocab_size", "expected_precision"),
    [
        (65_536, np.uint16),
        (65_537, np.uint32),
    ],
)
def test_required_precision_selects_smallest_supported_dtype(
    vocab_size: int, expected_precision: TokenIdPrecision
) -> None:
    """Select uint16 through its full capacity, then promote to uint32."""
    assert _get_required_precision(vocab_size) is expected_precision


@pytest.mark.parametrize(
    ("precision", "token_ids"),
    [
        (np.uint16, [0, 65_535]),
        (np.uint32, [0, 65_536]),
    ],
)
def test_save_tokenized_to_file_uses_requested_precision(
    tmp_path: Path, precision: TokenIdPrecision, token_ids: list[int]
) -> None:
    """Write raw token IDs in the dtype selected during preparation."""
    file_path = tmp_path / "tokens.bin"

    _save_tokenized_to_file(file_path, token_ids, precision)

    assert np.fromfile(file_path, dtype=precision).tolist() == token_ids


def test_corpus_metadata_json_round_trip(tmp_path: Path) -> None:
    """Preserve loader-relevant metadata in a portable JSON representation."""
    path = tmp_path / "metadata.json"
    metadata = CorpusMetadata(
        train_token_count=10,
        val_token_count=4,
        token_id_dtype="uint16",
        train_file="train.bin",
        val_file="val.bin",
        tokenizer_file="tokenizer.json",
        vocab_size=26,
    )

    metadata.to_json(path)

    assert CorpusMetadata.from_json(path) == metadata
