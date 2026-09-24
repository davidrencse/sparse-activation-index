from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn, Protocol

import numpy as np

from .errors import CorruptIndexError
from .layout import Array, CorpusFile, PostingsFile

_ABI_VERSION = 1
_LIBRARY_NAMES = ("_kernel.dll", "_kernel.so", "_kernel.dylib")
_KERNEL_ERRORS = {
    -1: "posting bounds are out of range",
    -2: "posting lists grew while being read",
    -4: "context window crosses a segment boundary",
}


class MappedSegment:
    def __init__(self, base: int, postings: PostingsFile, corpus: CorpusFile) -> None:
        self.base = base
        self.postings = postings
        self.corpus = corpus


class Kernel(Protocol):
    def counts(self, feature: int) -> Array: ...

    def gather(self, feature: int) -> tuple[Array, Array]: ...

    def top_k(self, feature: int, k: int) -> tuple[Array, Array]: ...

    def select(self, feature: int, ranks: Array) -> tuple[Array, Array]: ...

    def windows(
        self, feature: int, centers: Array, lows: Array, highs: Array, radius: int
    ) -> tuple[Array, Array]: ...


def rank_order(positions: Array, scores: Array) -> Array:
    return np.lexsort((positions, -scores))


class NumpyKernel:
    def __init__(self, segments: Sequence[MappedSegment]) -> None:
        self._segments = segments
        self._bases = np.array([segment.base for segment in segments], dtype=np.int64)

    def counts(self, feature: int) -> Array:
        bounds = (segment.postings.bounds(feature) for segment in self._segments)
        return np.fromiter((end - begin for begin, end in bounds), np.int64, len(self._segments))

    def gather(self, feature: int) -> tuple[Array, Array]:
        return self._merge(
            [self._slice(segment, *segment.postings.bounds(feature)) for segment in self._segments]
        )

    def top_k(self, feature: int, k: int) -> tuple[Array, Array]:
        candidates = []
        for segment in self._segments:
            begin, end = segment.postings.bounds(feature)
            if begin != end:
                candidates.append((segment.postings.peak(feature), segment, begin, end))
        candidates.sort(key=lambda candidate: -candidate[0])
        positions, scores = self._merge([])
        for peak, segment, begin, end in candidates:
            if k <= 0 or (len(scores) == k and peak < scores[-1]):
                break
            positions, scores = self._merge([(positions, scores), self._slice(segment, begin, end)])
            order = rank_order(positions, scores)[:k]
            positions, scores = positions[order], scores[order]
        return positions, scores

    def select(self, feature: int, ranks: Array) -> tuple[Array, Array]:
        ends = np.cumsum(self.counts(feature))
        parts = []
        cursor = 0
        for index in np.unique(np.searchsorted(ends, ranks, side="right")):
            segment = self._segments[index]
            stop = int(np.searchsorted(ranks, ends[index]))
            begin, end = segment.postings.bounds(feature)
            events = ranks[cursor:stop] - (ends[index] - (end - begin)) + begin
            parts.append(
                (
                    segment.postings.positions[events].astype(np.int64) + segment.base,
                    segment.postings.scores[events],
                )
            )
            cursor = stop
        return self._merge(parts)

    def windows(
        self, feature: int, centers: Array, lows: Array, highs: Array, radius: int
    ) -> tuple[Array, Array]:
        shape = (len(centers), 2 * radius + 1)
        tokens = np.full(shape, -1, dtype=np.int64)
        overlay = np.zeros(shape, dtype=np.float32)
        for row, (center, low, high) in enumerate(zip(centers, lows, highs, strict=True)):
            segment = self._segments[int(np.searchsorted(self._bases, low, side="right")) - 1]
            shift = int(low - center) + radius
            begin, end = int(low) - segment.base, int(high) - segment.base
            tokens[row, shift : shift + end - begin] = segment.corpus.tokens[begin:end]
            first, last = segment.postings.bounds(feature)
            local = segment.postings.positions[first:last]
            start, stop = np.searchsorted(local, [begin, end])
            columns = local[start:stop].astype(np.int64) - begin + shift
            overlay[row, columns] = segment.postings.scores[first + start : first + stop]
        return tokens, overlay

    @staticmethod
    def _slice(segment: MappedSegment, begin: int, end: int) -> tuple[Array, Array]:
        return (
            segment.postings.positions[begin:end].astype(np.int64) + segment.base,
            segment.postings.scores[begin:end],
        )

    @staticmethod
    def _merge(parts: Sequence[tuple[Array, Array]]) -> tuple[Array, Array]:
        if not parts:
            return np.empty(0, np.int64), np.empty(0, np.float32)
        return (
            np.concatenate([positions for positions, _ in parts]),
            np.concatenate([scores for _, scores in parts]),
        )


class _SegmentView(ctypes.Structure):
    _fields_ = (
        ("keys", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("scores", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("peaks", ctypes.c_void_p),
        ("tokens", ctypes.c_void_p),
        ("base", ctypes.c_int64),
        ("event_count", ctypes.c_uint64),
        ("token_count", ctypes.c_uint64),
        ("key_count", ctypes.c_uint32),
        ("key_width", ctypes.c_uint32),
        ("position_width", ctypes.c_uint32),
        ("token_width", ctypes.c_uint32),
    )


def _load_library() -> ctypes.CDLL | None:
    from importlib.resources import files

    for name in _LIBRARY_NAMES:
        candidate = files(__package__).joinpath(name)
        if isinstance(candidate, Path) and candidate.is_file():
