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

