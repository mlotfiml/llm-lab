import string
from pathlib import Path
from unittest.mock import Mock

import pytest

import llmlab.data.char_tokenizer as char_tokenizer_module
from llmlab.data.char_tokenizer import CharacterTokenizer, SerializedTokenizer


@pytest.fixture
def tokenizer() -> CharacterTokenizer:
    return CharacterTokenizer()


@pytest.fixture
def string_corpus() -> str:
    return string.ascii_lowercase


@pytest.fixture
def list_of_strings_corpus() -> list[str]:
    return [c for c in string.ascii_lowercase]


def test_init_creates_none_attributes(tokenizer: CharacterTokenizer):
    assert all([item is None for item in (tokenizer.chars, tokenizer.stoi, tokenizer.itos)])


def test_fit_works_with_string_corpus(tokenizer: CharacterTokenizer, string_corpus: str):
    tokenizer.fit(string_corpus)

    assert tokenizer.chars == [c for c in string.ascii_lowercase]


def test_fit_works_with_list_of_strings(
    tokenizer: CharacterTokenizer, list_of_strings_corpus: list[str]
):
    tokenizer.fit(list_of_strings_corpus)

    assert tokenizer.chars == [c for c in string.ascii_lowercase]


def test_fit_refits_when_called_again(
    tokenizer: CharacterTokenizer, list_of_strings_corpus: list[str]
):
    tokenizer.fit(list_of_strings_corpus)

    tokenizer.fit(list_of_strings_corpus + ["é"])

    assert tokenizer.chars == sorted([c for c in string.ascii_lowercase] + ["é"])


def test_fit_logs_warning_when_refitting(
    tokenizer: CharacterTokenizer, list_of_strings_corpus: list[str], monkeypatch
):
    mock_logger = Mock()
    monkeypatch.setattr(char_tokenizer_module, "logger", mock_logger)

    tokenizer.fit(list_of_strings_corpus)
    tokenizer.fit(list_of_strings_corpus)

    mock_logger.warning.assert_called_once_with(
        "Tokenizer has already been fitted. Replacing vocabulary."
    )


@pytest.mark.parametrize(
    "operation",
    [
        lambda tokenizer: tokenizer.encode("hello"),
        lambda tokenizer: tokenizer.decode([0, 1]),
        lambda tokenizer: tokenizer.vocab_size,
    ],
)
def test_unfitted_tokenizer_operations_raise_runtime_error(
    tokenizer: CharacterTokenizer,
    operation,
):
    with pytest.raises(RuntimeError, match="Tokenizer must be fitted"):
        operation(tokenizer)


@pytest.mark.parametrize("input_string", ["abc", "aouleowq", "dog", "cat"])
def test_encode_and_decode_round_trip(
    tokenizer: CharacterTokenizer, string_corpus: str, input_string: str
):
    tokenizer.fit(string_corpus)

    assert tokenizer.decode(tokenizer.encode(input_string)) == input_string


def test_vocab_size_returns_number_of_unique_characters(
    tokenizer: CharacterTokenizer, string_corpus: str
):
    tokenizer.fit(string_corpus)

    assert tokenizer.vocab_size == len(string.ascii_lowercase)


@pytest.mark.parametrize("text", ["abceé", "dog cat"])
def test_encode_raises_for_unknown_characters(
    tokenizer: CharacterTokenizer, string_corpus: str, text: str
):
    tokenizer.fit(string_corpus)

    with pytest.raises(KeyError):
        tokenizer.encode(text)


@pytest.mark.parametrize("token_ids", [[1, 2, 256]])
def test_decode_raises_for_unknown_token_ids(
    tokenizer: CharacterTokenizer, string_corpus: str, token_ids: list[int]
):
    tokenizer.fit(string_corpus)

    with pytest.raises(KeyError):
        tokenizer.decode(token_ids)


def test_from_serialized_keeps_char_order():
    settings = SerializedTokenizer.model_validate(
        {"tokenizer_type": "character", "vocabulary": ["b", "a"]}
    )

    tokenizer = CharacterTokenizer.from_serialized(settings)

    assert tokenizer.chars == ["b", "a"]
    assert tokenizer.encode("ab") == [1, 0]


def test_serialization_round_trip(
    tokenizer: CharacterTokenizer, string_corpus: str, tmp_path: Path
):
    tokenizer.fit(string_corpus)

    path = tmp_path / "tokenizer.json"

    tokenizer.to_json(path)
    loaded = CharacterTokenizer.from_json(path)

    assert loaded.chars == tokenizer.chars
    assert loaded.encode("abc") == tokenizer.encode("abc")
    assert loaded.decode([0, 1, 2]) == tokenizer.decode([0, 1, 2])
