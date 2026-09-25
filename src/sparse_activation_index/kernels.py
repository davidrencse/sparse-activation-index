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
            library = ctypes.CDLL(str(candidate))
            break
    else:
        return None
    library.sai_abi_version.restype = ctypes.c_uint32
    if library.sai_abi_version() != _ABI_VERSION:
        raise ImportError("the native kernel does not match this package version")
    pointer, size, i64, u32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_uint32
    prefix: list[Any] = [pointer, size, u32]
    signatures: dict[str, list[Any]] = {
        "sai_count": [pointer],
        "sai_gather": [pointer, pointer, i64],
        "sai_top_k": [i64, pointer, pointer],
        "sai_select": [pointer, i64, pointer, pointer],
        "sai_windows": [pointer, pointer, pointer, i64, i64, pointer, pointer],
    }
    for symbol, arguments in signatures.items():
        function = getattr(library, symbol)
        function.argtypes = prefix + arguments
        function.restype = i64
    return library


_LIBRARY = _load_library()


def native_available() -> bool:
    return _LIBRARY is not None


def _fail(code: int) -> NoReturn:
    if code == -3:
        raise MemoryError("the native kernel ran out of memory")
    raise CorruptIndexError(_KERNEL_ERRORS.get(code, f"native kernel error {code}"))


def _checked(code: int) -> int:
    if code < 0:
        _fail(code)
    return code


class NativeKernel:
    def __init__(self, segments: Sequence[MappedSegment]) -> None:
        if _LIBRARY is None:
            raise RuntimeError("the native kernel is not installed")
        self._library = _LIBRARY
        self._segments = segments
        self._views = (_SegmentView * len(segments))(*map(self._view, segments))
        self._address = ctypes.addressof(self._views)
        self._size = len(segments)

    @staticmethod
    def _view(segment: MappedSegment) -> _SegmentView:
        postings, corpus = segment.postings, segment.corpus
        shape = postings.shape
        return _SegmentView(
            keys=postings.keys.ctypes.data if shape.sparse else None,
            offsets=postings.offsets.ctypes.data,
            scores=postings.scores.ctypes.data,
            positions=postings.positions.ctypes.data,
            peaks=postings.peaks.ctypes.data if shape.peaks else None,
            tokens=corpus.tokens.ctypes.data,
            base=segment.base,
            event_count=shape.event_count,
            token_count=shape.token_count,
            key_count=shape.slot_count,
            key_width=shape.key_dtype.itemsize,
            position_width=shape.position_width,
            token_width=corpus.shape.token_width,
        )

    def counts(self, feature: int) -> Array:
        counts = np.empty(self._size, dtype=np.int64)
        _checked(self._library.sai_count(self._address, self._size, feature, counts.ctypes.data))
        return counts

    def gather(self, feature: int) -> tuple[Array, Array]:
        total = int(self.counts(feature).sum())
        positions = np.empty(total, dtype=np.int64)
        scores = np.empty(total, dtype=np.float32)
        _checked(
            self._library.sai_gather(
                self._address,
                self._size,
                feature,
                positions.ctypes.data,
                scores.ctypes.data,
                total,
            )
        )
        return positions, scores

    def top_k(self, feature: int, k: int) -> tuple[Array, Array]:
        positions = np.empty(max(k, 0), dtype=np.int64)
        scores = np.empty(max(k, 0), dtype=np.float32)
        found = _checked(
            self._library.sai_top_k(
                self._address, self._size, feature, k, positions.ctypes.data, scores.ctypes.data
            )
        )
        return positions[:found], scores[:found]

    def select(self, feature: int, ranks: Array) -> tuple[Array, Array]:
        ranks = np.ascontiguousarray(ranks, dtype=np.int64)
        positions = np.empty(len(ranks), dtype=np.int64)
        scores = np.empty(len(ranks), dtype=np.float32)
        found = _checked(
            self._library.sai_select(
                self._address,
                self._size,
                feature,
                ranks.ctypes.data,
                len(ranks),
                positions.ctypes.data,
                scores.ctypes.data,
            )
        )
        if found != len(ranks):
            raise IndexError("rank exceeds the number of events for this feature")
        return positions, scores

    def windows(
        self, feature: int, centers: Array, lows: Array, highs: Array, radius: int
    ) -> tuple[Array, Array]:
        shape = (len(centers), 2 * radius + 1)
        tokens = np.full(shape, -1, dtype=np.int64)
        overlay = np.zeros(shape, dtype=np.float32)
        centers, lows, highs = (
            np.ascontiguousarray(values, dtype=np.int64) for values in (centers, lows, highs)
        )
        _checked(
            self._library.sai_windows(
                self._address,
                self._size,
                feature,
                centers.ctypes.data,
                lows.ctypes.data,
                highs.ctypes.data,
                len(centers),
                radius,
                tokens.ctypes.data,
                overlay.ctypes.data,
            )
        )
        return tokens, overlay


def create_kernel(segments: Sequence[MappedSegment], native: bool | None = None) -> Kernel:
    if native is None:
        native = native_available()
    return NativeKernel(segments) if native else NumpyKernel(segments)
