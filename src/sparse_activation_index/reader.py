from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np

from .errors import CorruptIndexError
from .kernels import Kernel, MappedSegment, create_kernel
from .layout import Array, CorpusFile, PostingsFile
from .manifest import IndexDirectory, Manifest, SegmentEntry
from .records import Document

_OPEN_ATTEMPTS = 10


@dataclass(frozen=True, slots=True)
class DomainTable:
    names: tuple[str, ...]
    sequence_domains: Array
    token_counts: Array
    document_counts: Array


class Snapshot:
    def __init__(
        self,
        directory: IndexDirectory,
        manifest: Manifest,
        segments: list[MappedSegment],
        native: bool | None,
    ) -> None:
        self.manifest = manifest
        self.segments = segments
        self.kernel: Kernel = create_kernel(segments, native)
        self._directory = directory

    @classmethod
    def open(cls, root: Path, native: bool | None = None) -> Self:
        directory = IndexDirectory(root)
        for attempt in range(_OPEN_ATTEMPTS):
            try:
                manifest = directory.load()
                segments = [cls._map(directory, entry) for entry in manifest.segments]
            except FileNotFoundError:
                if not directory.exists() or attempt == _OPEN_ATTEMPTS - 1:
                    raise
            else:
                return cls(directory, manifest, segments, native)
        raise AssertionError("unreachable")

    @staticmethod
    def _map(directory: IndexDirectory, entry: SegmentEntry) -> MappedSegment:
        postings = PostingsFile.open(entry.postings.check_size(directory.segments))
        corpus = CorpusFile.open(entry.corpus.check_size(directory.segments))
        if (
            postings.shape.token_count != entry.token_count
            or postings.shape.event_count != entry.event_count
            or corpus.shape.token_count != entry.token_count
            or corpus.shape.sequence_count != entry.sequence_count
        ):
            raise CorruptIndexError(f"segment {entry.postings.name} disagrees with the manifest")
        return MappedSegment(entry.token_start, postings, corpus)

    def verify_checksums(self) -> None:
        for entry in self.manifest.segments:
            entry.postings.check_content(self._directory.segments)
            entry.corpus.check_content(self._directory.segments)

    def persistent_bytes(self) -> int:
        return self._directory.persistent_bytes(self.manifest)

    @cached_property
    def feature_counts(self) -> Array:
        counts = np.zeros(self.manifest.spec.feature_count, dtype=np.int64)
        for segment in self.segments:
            counts += segment.postings.feature_counts()
        return counts

    @cached_property
    def sequence_ends(self) -> Array:
        parts = [
            segment.corpus.sequence_ends.astype(np.int64) + segment.base
            for segment in self.segments
        ]
        return np.concatenate(parts) if parts else np.empty(0, np.int64)

    @cached_property
    def sequence_documents(self) -> Array:
        parts = [segment.corpus.sequence_documents for segment in self.segments]
        return np.concatenate(parts) if parts else np.empty(0, np.uint32)

    @cached_property
    def documents(self) -> tuple[Document, ...]:
        return tuple(
            Document.from_line(line)
            for segment in self.segments
            for line in segment.corpus.documents.tobytes().splitlines()
        )

    @cached_property
    def domains(self) -> DomainTable:
        names = tuple(sorted({document.domain for document in self.documents}))
        codes = {name: code for code, name in enumerate(names)}
        document_domains = np.array(
            [codes[document.domain] for document in self.documents], dtype=np.int64
        )
        sequence_domains = document_domains[self.sequence_documents]
        lengths = np.diff(self.sequence_ends, prepend=0)
        tokens = np.bincount(sequence_domains, weights=lengths, minlength=len(names))
        return DomainTable(
            names,
            sequence_domains,
            tokens.astype(np.int64),
            np.bincount(document_domains, minlength=len(names)),
        )

    @cached_property
    def token_counts(self) -> Array:
        size = self.manifest.spec.vocabulary_size
        counts = np.zeros(size, dtype=np.int64)
        for segment in self.segments:
            counts += np.bincount(segment.corpus.tokens, minlength=size)
        return counts

    def tokens_at(self, positions: Array) -> Array:
        tokens = np.empty(len(positions), dtype=np.int64)
        bases = np.array([segment.base for segment in self.segments], dtype=np.int64)
        owners = np.searchsorted(bases, positions, side="right") - 1
        for owner in np.unique(owners):
            chosen = owners == owner
            segment = self.segments[owner]
            tokens[chosen] = segment.corpus.tokens[positions[chosen] - segment.base]
        return tokens

    def sequences_at(self, positions: Array) -> Array:
        return np.searchsorted(self.sequence_ends, positions, side="right")
