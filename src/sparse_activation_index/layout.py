from __future__ import annotations

import mmap
import struct
import zlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from .errors import CorruptIndexError

Array = npt.NDArray[Any]

_ALIGNMENT = 64
_VERSION = 1
_POSTINGS_MAGIC = b"SAIPOST\0"
_CORPUS_MAGIC = b"SAICORP\0"
_POSTINGS_HEADER = struct.Struct("<8sHBBBB2xIIQQ")
_CORPUS_HEADER = struct.Struct("<8sHB5xQQQ")
_CHECKSUM = struct.Struct("<I")

COMPACT_POSITION_TOKENS = 1 << 16
MAX_SEGMENT_EVENTS = (1 << 32) - 1
MAX_SEGMENT_TOKENS = 1 << 32


class DirectoryKind(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"
    ADAPTIVE = "adaptive"


class PositionKind(StrEnum):
    COMPACT = "compact"
    WIDE = "wide"


def unsigned_dtype(exclusive_limit: int) -> np.dtype[Any]:
    return np.dtype("<u2") if exclusive_limit <= 1 << 16 else np.dtype("<u4")


@dataclass(frozen=True, slots=True)
class LayoutPolicy:
    segment_tokens: int = COMPACT_POSITION_TOKENS
    directory: DirectoryKind = DirectoryKind.ADAPTIVE
    positions: PositionKind = PositionKind.COMPACT
    peaks: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.segment_tokens <= MAX_SEGMENT_TOKENS:
            raise ValueError(f"segment_tokens out of range: {self.segment_tokens}")

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> Self:
        return cls(
            int(value["segment_tokens"]),
            DirectoryKind(value["directory"]),
            PositionKind(value["positions"]),
            bool(value["peaks"]),
        )

    def position_width(self, token_count: int) -> int:
        compact = self.positions is PositionKind.COMPACT
        return 2 if compact and token_count <= COMPACT_POSITION_TOKENS else 4

    def uses_sparse_directory(self, feature_count: int, key_count: int) -> bool:
        if self.directory is not DirectoryKind.ADAPTIVE:
            return self.directory is DirectoryKind.SPARSE
        peak_bytes = 4 if self.peaks else 0
        key_bytes = unsigned_dtype(feature_count).itemsize
        sparse_bytes = key_count * (key_bytes + 4 + peak_bytes)
        return sparse_bytes < feature_count * (4 + peak_bytes)


def _align(offset: int) -> int:
    return -(-offset // _ALIGNMENT) * _ALIGNMENT


@dataclass(frozen=True, slots=True)
class _Section:
    name: str
    dtype: np.dtype[Any]
    length: int


def _place(sections: list[_Section]) -> tuple[dict[str, tuple[int, _Section]], int]:
    placed: dict[str, tuple[int, _Section]] = {}
    cursor = _ALIGNMENT
    for section in sections:
        cursor = _align(cursor)
        placed[section.name] = (cursor, section)
        cursor += section.length * section.dtype.itemsize
    return placed, cursor


def _map_sections(
    path: Path, sections: list[_Section], header: bytes | None
) -> tuple[mmap.mmap, dict[str, Array]]:
    placed, size = _place(sections)
    if header is None:
        with path.open("rb") as stream:
            if path.stat().st_size != size:
                raise CorruptIndexError(f"{path}: file length disagrees with its header")
            mapping = mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_READ)
    else:
        with path.open("w+b") as stream:
            stream.truncate(size)
            mapping = mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_WRITE)
        mapping[: len(header)] = header
    arrays = {
        name: np.frombuffer(mapping, section.dtype, section.length, offset)
        for name, (offset, section) in placed.items()
    }
    return mapping, arrays


def _seal(header: bytes) -> bytes:
    return header + _CHECKSUM.pack(zlib.crc32(header))


def _read_header(path: Path, layout: struct.Struct, magic: bytes) -> tuple[Any, ...]:
    with path.open("rb") as stream:
        raw = stream.read(layout.size + _CHECKSUM.size)
    if len(raw) != layout.size + _CHECKSUM.size:
        raise CorruptIndexError(f"{path}: truncated header")
    body = raw[: layout.size]
    if _CHECKSUM.unpack(raw[layout.size :])[0] != zlib.crc32(body):
        raise CorruptIndexError(f"{path}: header checksum mismatch")
    fields = layout.unpack(body)
    if fields[0] != magic:
        raise CorruptIndexError(f"{path}: unexpected file type")
    if fields[1] != _VERSION:
        raise CorruptIndexError(f"{path}: unsupported format version {fields[1]}")
    return fields[2:]


@dataclass(frozen=True, slots=True)
class PostingsShape:
    feature_count: int
    key_count: int
    token_count: int
    event_count: int
    position_width: int
    sparse: bool
    peaks: bool

    def __post_init__(self) -> None:
        if self.event_count > MAX_SEGMENT_EVENTS:
            raise ValueError(f"segment holds {self.event_count} events, above the uint32 limit")

    @property
    def key_dtype(self) -> np.dtype[Any]:
        return unsigned_dtype(self.feature_count)

    @property
    def slot_count(self) -> int:
        return self.key_count if self.sparse else self.feature_count

    def sections(self) -> list[_Section]:
        return [
            _Section("keys", self.key_dtype, self.key_count if self.sparse else 0),
            _Section("offsets", np.dtype("<u4"), self.slot_count + 1),
            _Section("peaks", np.dtype("<f4"), self.slot_count if self.peaks else 0),
            _Section("scores", np.dtype("<f4"), self.event_count),
            _Section("positions", np.dtype(f"<u{self.position_width}"), self.event_count),
        ]

    def header(self) -> bytes:
        return _seal(
            _POSTINGS_HEADER.pack(
                _POSTINGS_MAGIC,
                _VERSION,
                self.sparse,
                self.peaks,
                self.position_width,
                self.key_dtype.itemsize,
                self.feature_count,
                self.key_count,
                self.token_count,
                self.event_count,
            )
        )


class PostingsFile:
    def __init__(self, shape: PostingsShape, mapping: mmap.mmap, arrays: dict[str, Array]) -> None:
        self.shape = shape
        self.keys = arrays["keys"]
        self.offsets = arrays["offsets"]
        self.peaks = arrays["peaks"]
        self.scores = arrays["scores"]
        self.positions = arrays["positions"]
        self._mapping = mapping

    @classmethod
    def create(cls, path: Path, shape: PostingsShape) -> Self:
        return cls(shape, *_map_sections(path, shape.sections(), shape.header()))

    @classmethod
    def open(cls, path: Path) -> Self:
        fields = _read_header(path, _POSTINGS_HEADER, _POSTINGS_MAGIC)
        sparse, peaks, position_width, key_width, features, keys, tokens, events = fields
        if position_width not in (2, 4) or keys > features:
            raise CorruptIndexError(f"{path}: invalid header fields")
        shape = PostingsShape(
            features, keys, tokens, events, position_width, bool(sparse), bool(peaks)
        )
        if key_width != shape.key_dtype.itemsize:
            raise CorruptIndexError(f"{path}: key width disagrees with the feature count")
        opened = cls(shape, *_map_sections(path, shape.sections(), None))
        if opened.offsets[0] != 0 or opened.offsets[-1] != events:
            raise CorruptIndexError(f"{path}: posting directory does not cover all events")
        return opened

    def flush(self) -> None:
        self._mapping.flush()

    def feature_counts(self) -> Array:
        counts = np.diff(self.offsets.astype(np.int64))
        if not self.shape.sparse:
            return counts
        dense = np.zeros(self.shape.feature_count, dtype=np.int64)
        dense[self.keys] = counts
        return dense

    def event_features(self) -> Array:
        keys = self.keys if self.shape.sparse else np.arange(self.shape.feature_count, dtype="<u4")
        counts: Array = np.diff(self.offsets.astype(np.int64))
        return np.repeat(keys, counts)

    def bounds(self, feature: int) -> tuple[int, int]:
        slot = feature
        if self.shape.sparse:
            slot = int(np.searchsorted(self.keys, feature))
            if slot == len(self.keys) or self.keys[slot] != feature:
                return 0, 0
        elif feature >= self.shape.feature_count:
            return 0, 0
        begin, end = int(self.offsets[slot]), int(self.offsets[slot + 1])
        if not begin <= end <= self.shape.event_count:
            raise CorruptIndexError(f"feature {feature}: posting bounds are out of range")
        return begin, end

    def peak(self, feature: int) -> float:
        if not self.shape.peaks:
            return float("inf")
        slot = int(np.searchsorted(self.keys, feature)) if self.shape.sparse else feature
        return float(self.peaks[slot])


@dataclass(frozen=True, slots=True)
class CorpusShape:
    token_count: int
    sequence_count: int
    document_bytes: int
    token_width: int

    def sections(self) -> list[_Section]:
        return [
            _Section("tokens", np.dtype(f"<u{self.token_width}"), self.token_count),
            _Section("sequence_ends", np.dtype("<u4"), self.sequence_count),
            _Section("sequence_documents", np.dtype("<u4"), self.sequence_count),
            _Section("documents", np.dtype("u1"), self.document_bytes),
        ]

    def header(self) -> bytes:
        return _seal(
            _CORPUS_HEADER.pack(
                _CORPUS_MAGIC,
                _VERSION,
                self.token_width,
                self.token_count,
                self.sequence_count,
                self.document_bytes,
            )
        )


class CorpusFile:
    def __init__(self, shape: CorpusShape, mapping: mmap.mmap, arrays: dict[str, Array]) -> None:
        self.shape = shape
        self.tokens = arrays["tokens"]
        self.sequence_ends = arrays["sequence_ends"]
        self.sequence_documents = arrays["sequence_documents"]
        self.documents = arrays["documents"]
        self._mapping = mapping

    @classmethod
    def create(cls, path: Path, shape: CorpusShape) -> Self:
        return cls(shape, *_map_sections(path, shape.sections(), shape.header()))

    @classmethod
    def open(cls, path: Path) -> Self:
        width, tokens, sequences, document_bytes = _read_header(path, _CORPUS_HEADER, _CORPUS_MAGIC)
        if width not in (2, 4):
            raise CorruptIndexError(f"{path}: invalid token width")
        shape = CorpusShape(tokens, sequences, document_bytes, width)
        opened = cls(shape, *_map_sections(path, shape.sections(), None))
        if sequences == 0 or opened.sequence_ends[-1] != tokens:
            raise CorruptIndexError(f"{path}: sequence table does not cover all tokens")
        return opened

    def flush(self) -> None:
        self._mapping.flush()
