from pathlib import Path

import numpy as np

from llmlab.data.char_tokenizer import CharacterTokenizer

type TokenIdPrecision = type[np.uint16] | type[np.uint32] | type[np.uint64]


def prepare_data(corpus_path: str, train_pct: float, output_folder: Path | str):
    if isinstance(output_folder, str):
        output_folder = Path(output_folder)

    _require_folder(output_folder)

    with open(corpus_path, encoding="utf-8") as f:
        text = f.read()

    train_text, val_text = _split_train_val(text, train_pct)

    tokenizer = CharacterTokenizer()
    tokenizer.fit(train_text)

    train_tokens = tokenizer.encode(train_text)
    val_tokens = tokenizer.encode(val_text)

    required_precision = _get_required_precision(tokenizer.vocab_size)

    for subset_name, token_ids in (("train", train_tokens), ("val", val_tokens)):
        file_name = output_folder / f"{subset_name}.bin"
        _save_tokenized_to_file(file_name, token_ids, required_precision)

    tokenizer.to_json(output_folder / "tokenizer.json")


def _split_train_val(corpus: str, train_pct: float) -> tuple[str, str]:
    split_index = int(len(corpus) * train_pct)

    train_text = corpus[:split_index]
    val_text = corpus[split_index:]

    return train_text, val_text


def _save_tokenized_to_file(
    file_path: Path, token_ids: list[int], required_precision: TokenIdPrecision = np.uint64
) -> None:
    token_ids_np = np.asarray(token_ids, dtype=required_precision)
    token_ids_np.tofile(file_path)


def _get_required_precision(vocab_size: int) -> TokenIdPrecision:
    if vocab_size <= 0:
        raise ValueError("Vocabulary size must be positive.")

    if vocab_size <= 65_536:
        return np.uint16
    elif vocab_size <= 4_294_967_296:
        return np.uint32
    else:
        return np.uint64


def _require_folder(output_folder: Path) -> None:
    if output_folder.exists():
        if output_folder.is_file():
            raise ValueError("Output folder is a file.")
        elif output_folder.is_dir():
            pass
    else:
        output_folder.mkdir()
