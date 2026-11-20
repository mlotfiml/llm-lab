import json
from pathlib import Path
from typing import Literal, Self

import structlog
from pydantic import BaseModel

logger = structlog.get_logger(__name__)


class SerializedTokenizer(BaseModel):
    tokenizer_type: Literal["character"]
    vocabulary: list[str]


class CharacterTokenizer:
    def __init__(self) -> None:
        self.chars: list[str] | None = None
        self.stoi: dict[str, int] | None = None
        self.itos: dict[int, str] | None = None

    def fit(self, corpus: str | list[str]) -> None:
        try:
            self._require_fitted()
            logger.warning("Tokenizer has already been fitted. Replacing vocabulary.")
        except RuntimeError:
            logger.info("Tokenizer fitting started.")

        if any([(not isinstance(c, str)) for c in corpus]):
            raise ValueError("Only supporting strings.")
        if isinstance(corpus, list):
            chars = sorted(set("".join(corpus)))
        else:
            chars = sorted(set(corpus))
        self.chars = chars
        self._set_mappings_from_chars(chars)
        logger.info(f"Tokenizer fitted. Vocabulary size: {self.vocab_size}")

    def _set_mappings_from_chars(self, chars: list[str]) -> None:
        self.stoi = {char: index for index, char in enumerate(chars)}
        self.itos = {index: char for index, char in enumerate(chars)}

    def encode(self, s: str):
        _, stoi, _ = self._require_fitted()
        return [stoi[c] for c in s]

    def decode(self, i_arr: list[int]):
        _, _, itos = self._require_fitted()
        return "".join([itos[i] for i in i_arr])

    def _require_fitted(self) -> tuple[list[str], dict[str, int], dict[int, str]]:
        if self.chars is None or self.stoi is None or self.itos is None:
            raise RuntimeError("Tokenizer must be fitted before use.")
        return self.chars, self.stoi, self.itos

    @property
    def vocab_size(self):
        chars, _, _ = self._require_fitted()
        return len(chars)

    @classmethod
    def from_serialized(cls, settings: SerializedTokenizer) -> Self:
        self = cls()
        self.chars = list(settings.vocabulary)
        self._set_mappings_from_chars(self.chars)

        return self

    @classmethod
    def from_json(cls, path: Path) -> Self:
        with open(path) as f:
            raw_json = json.load(f)

        settings = SerializedTokenizer.model_validate(raw_json)
        return cls.from_serialized(settings)

    def to_json(self, path: Path) -> None:
        chars, _, _ = self._require_fitted()
        settings = SerializedTokenizer(tokenizer_type="character", vocabulary=chars)

        with open(path, "w") as f:
            json.dump(settings.model_dump(), f)
