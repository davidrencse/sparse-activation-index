from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any, Protocol, Self

import numpy as np

from .errors import InvalidActivationError
from .layout import Array


@dataclass(frozen=True, slots=True)
class IndexSpec:
    feature_count: int
    vocabulary_size: int
    provenance: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not 0 < self.feature_count < 1 << 32:
            raise ValueError(f"feature_count out of range: {self.feature_count}")
        if not 0 < self.vocabulary_size <= 1 << 32:
            raise ValueError(f"vocabulary_size out of range: {self.vocabulary_size}")

    @classmethod
    def create(cls, feature_count: int, vocabulary_size: int, **provenance: str) -> Self:
        return cls(feature_count, vocabulary_size, tuple(sorted(provenance.items())))

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> Self:
        return cls.create(
            int(value["feature_count"]), int(value["vocabulary_size"]), **value["provenance"]
        )

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "provenance": dict(self.provenance)}


@dataclass(frozen=True, slots=True)
class Document:
    key: str
    domain: str
    license: str = ""

    def to_line(self) -> bytes:
        return (
            json.dumps([self.key, self.domain, self.license], ensure_ascii=False).encode() + b"\n"
        )

    @classmethod
    def from_line(cls, line: bytes) -> Self:
        return cls(*json.loads(line))


@dataclass(frozen=True, slots=True)
class ActivationSequence:
    document: Document
    tokens: Array
    offsets: Array
    features: Array
    scores: Array

    def __post_init__(self) -> None:
        if len(self.tokens) == 0:
            raise InvalidActivationError("a sequence must contain at least one token")
        if not len(self.offsets) == len(self.features) == len(self.scores):
            raise InvalidActivationError("offsets, features and scores must have equal lengths")

    @classmethod
    def from_rows(cls, document: Document, tokens: Array, features: Array, scores: Array) -> Self:
        if not np.isfinite(scores).all():
            raise InvalidActivationError(f"document {document.key!r} has nonfinite scores")
        rows, columns = np.nonzero(scores > 0)
        return cls(document, tokens, rows, features[rows, columns], scores[rows, columns])


class ActivationSource(Protocol):
    @property
    def spec(self) -> IndexSpec: ...

    def sequences(self, start: int = 0) -> Iterator[ActivationSequence]: ...
