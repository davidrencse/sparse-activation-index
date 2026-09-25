from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

from .errors import CorruptIndexError, IncompatibleIndexError
from .layout import Array, unsigned_dtype
from .records import ActivationSequence, Document, IndexSpec
from .storage import publish_bytes

_FORMAT_VERSION = 1
_STATE = "state.json"
_LENGTHS = "lengths.u4"
_DOCUMENT_IDS = "sequence_documents.u4"
_DOCUMENTS = "documents.jsonl"
_TOKENS = "tokens.bin"
_FEATURES = "features.bin"
_SCORES = "scores.f4"
_FILES = (_LENGTHS, _DOCUMENT_IDS, _DOCUMENTS, _TOKENS, _FEATURES, _SCORES)


class TraceWriter:
    def __init__(self, root: Path, spec: IndexSpec, events_per_token: int) -> None:
        self._root = root
        self._spec = spec
        self._events_per_token = events_per_token
        self.token_count = 0
        self.sequence_count = 0
        self.document_count = 0
        self._last_document: Document | None = None

    def __enter__(self) -> Self:
        self._root.mkdir(parents=True, exist_ok=True)
        sizes = dict.fromkeys(_FILES, 0)
        if (self._root / _STATE).exists():
            state = _load_state(self._root)
            if (
                IndexSpec.from_json(state["spec"]) != self._spec
                or state["events_per_token"] != self._events_per_token
            ):
                raise IncompatibleIndexError(f"{self._root} holds a different extraction")
            sizes = state["sizes"]
            self.token_count = state["token_count"]
            self.sequence_count = state["sequence_count"]
            self.document_count = state["document_count"]
        self._streams = {name: (self._root / name).open("ab") for name in _FILES}
        for name, stream in self._streams.items():
            if stream.tell() < sizes[name]:
                raise CorruptIndexError(f"{self._root / name}: shorter than its committed length")
            if stream.tell() > sizes[name]:
                stream.truncate(sizes[name])
                stream.seek(sizes[name])
        if self.document_count:
            lines = (self._root / _DOCUMENTS).read_bytes().splitlines()
            self._last_document = Document.from_line(lines[-1])
        return self

    def __exit__(self, *_: object) -> None:
        for stream in self._streams.values():
            stream.close()

    def append(
        self,
        documents: Sequence[Document],
        lengths: Array,
        tokens: Array,
        features: Array,
        scores: Array,
    ) -> None:
        if not (
            len(tokens) == len(features) == len(scores) == int(np.sum(lengths))
            and features.shape == scores.shape == (len(tokens), self._events_per_token)
            and len(documents) == len(lengths)
        ):
            raise ValueError("trace batch arrays have inconsistent shapes")
        identifiers = np.empty(len(documents), dtype="<u4")
        for row, document in enumerate(documents):
            if document != self._last_document:
                self._streams[_DOCUMENTS].write(document.to_line())
                self._last_document = document
                self.document_count += 1
            identifiers[row] = self.document_count - 1
        self._write(_DOCUMENT_IDS, identifiers, "<u4")
        self._write(_LENGTHS, lengths, "<u4")
        self._write(_TOKENS, tokens, unsigned_dtype(self._spec.vocabulary_size))
        self._write(_FEATURES, features, unsigned_dtype(self._spec.feature_count))
        self._write(_SCORES, scores, "<f4")
        self.token_count += len(tokens)
        self.sequence_count += len(lengths)

    def commit(self) -> None:
        for stream in self._streams.values():
            stream.flush()
            os.fsync(stream.fileno())
        state = {
            "format_version": _FORMAT_VERSION,
            "spec": self._spec.to_json(),
            "events_per_token": self._events_per_token,
            "token_count": self.token_count,
            "sequence_count": self.sequence_count,
            "document_count": self.document_count,
            "sizes": {name: stream.tell() for name, stream in self._streams.items()},
        }
        publish_bytes(self._root / _STATE, json.dumps(state, indent=1).encode())

    def _write(self, name: str, values: Array, dtype: np.dtype[Any] | str) -> None:
        self._streams[name].write(np.ascontiguousarray(values, dtype=dtype).tobytes())


def _load_state(root: Path) -> dict[str, Any]:
    state: dict[str, Any] = json.loads((root / _STATE).read_bytes())
    if state["format_version"] != _FORMAT_VERSION:
        raise CorruptIndexError(f"unsupported trace version {state['format_version']}")
    return state


class Trace:
    def __init__(self, root: Path, token_limit: int | None = None) -> None:
        state = _load_state(root)
        spec = IndexSpec.from_json(state["spec"])
        sequence_count = int(state["sequence_count"])
        lengths = np.fromfile(root / _LENGTHS, "<u4", sequence_count).astype(np.int64)
        ends = np.cumsum(lengths)
        if token_limit is not None:
            sequence_count = int(np.searchsorted(ends, token_limit, side="right"))
            ends = ends[:sequence_count]
        self._spec = spec
        self.sequence_ends = ends
        self.sequence_documents = np.fromfile(root / _DOCUMENT_IDS, "<u4", sequence_count)
        self.token_count = int(ends[-1]) if sequence_count else 0
        self.events_per_token = int(state["events_per_token"])
        document_count = int(self.sequence_documents[-1]) + 1 if sequence_count else 0
        with (root / _DOCUMENTS).open("rb") as stream:
            lines = stream.read(state["sizes"][_DOCUMENTS]).splitlines()[:document_count]
        self.documents = tuple(Document.from_line(line) for line in lines)
        shape = (self.token_count, self.events_per_token)
        self.tokens = self._map(
            root / _TOKENS, unsigned_dtype(spec.vocabulary_size), (self.token_count,)
        )
        self.features = self._map(root / _FEATURES, unsigned_dtype(spec.feature_count), shape)
        self.scores = self._map(root / _SCORES, np.dtype("<f4"), shape)

    @staticmethod
    def _map(path: Path, dtype: np.dtype[Any], shape: tuple[int, ...]) -> Array:
        if shape[0] == 0:
            return np.empty(shape, dtype)
        return np.asarray(np.memmap(path, dtype, "r", shape=shape))

    @property
    def spec(self) -> IndexSpec:
        return self._spec

    @property
    def sequence_count(self) -> int:
        return len(self.sequence_ends)

    def sequences(self, start: int = 0) -> Iterator[ActivationSequence]:
        begin = int(self.sequence_ends[start - 1]) if start else 0
        for row in range(start, self.sequence_count):
            end = int(self.sequence_ends[row])
            yield ActivationSequence.from_rows(
                self.documents[self.sequence_documents[row]],
                self.tokens[begin:end],
                self.features[begin:end],
                self.scores[begin:end],
            )
            begin = end
