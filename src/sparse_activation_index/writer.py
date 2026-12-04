from __future__ import annotations

import uuid
from collections.abc import Iterable
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np

from .errors import IncompatibleIndexError, InvalidActivationError
from .layout import (
    Array,
    CorpusFile,
    CorpusShape,
    LayoutPolicy,
    PostingsFile,
    PostingsShape,
    unsigned_dtype,
)
from .manifest import IndexDirectory, Manifest, SegmentEntry
from .records import ActivationSequence, ActivationSource, Document, IndexSpec
from .storage import FileRecord, WriterLock, publish_staged, temporary_path


def new_segment_name() -> str:
    return uuid.uuid4().hex


def write_postings(
    target: Path,
    spec: IndexSpec,
    policy: LayoutPolicy,
    token_count: int,
    positions: Array,
    features: Array,
    scores: Array,
) -> FileRecord:
    features = features.astype(unsigned_dtype(spec.feature_count), copy=False)
    order = np.argsort(features, kind="stable")
    counts = np.bincount(features, minlength=spec.feature_count)
    keys = np.flatnonzero(counts)
    sparse = policy.uses_sparse_directory(spec.feature_count, len(keys))
    shape = PostingsShape(
        feature_count=spec.feature_count,
        key_count=len(keys),
        token_count=token_count,
        event_count=len(scores),
        position_width=policy.position_width(token_count),
        sparse=sparse,
        peaks=policy.peaks,
    )
    postings = PostingsFile.create(temporary_path(target), shape)
    if sparse:
        postings.keys[:] = keys
    postings.offsets[0] = 0
    postings.offsets[1:] = np.cumsum(counts[keys] if sparse else counts)
    postings.scores[:] = scores[order]
    postings.positions[:] = positions[order]
    if policy.peaks and len(scores):
        fill_peaks(postings)
    postings.flush()
    del postings
    publish_staged(target)
    return FileRecord.describe(target)


def fill_peaks(postings: PostingsFile) -> None:
    offsets = postings.offsets.astype(np.int64)
    occupied = np.flatnonzero(np.diff(offsets))
    postings.peaks[occupied] = np.maximum.reduceat(postings.scores, offsets[:-1][occupied])


def write_corpus(
    target: Path,
    vocabulary_size: int,
    tokens: Array,
    sequence_ends: Array,
    sequence_documents: Array,
    documents: bytes,
) -> FileRecord:
    shape = CorpusShape(
        token_count=len(tokens),
        sequence_count=len(sequence_ends),
        document_bytes=len(documents),
        token_width=unsigned_dtype(vocabulary_size).itemsize,
    )
    corpus = CorpusFile.create(temporary_path(target), shape)
    corpus.tokens[:] = tokens
    corpus.sequence_ends[:] = sequence_ends
    corpus.sequence_documents[:] = sequence_documents
    corpus.documents[:] = np.frombuffer(documents, dtype=np.uint8)
    corpus.flush()
    del corpus
    publish_staged(target)
    return FileRecord.describe(target)


class _SegmentBuffer:
    def __init__(self, spec: IndexSpec, token_start: int, document_start: int) -> None:
        self._spec = spec
        self.token_start = token_start
        self.document_start = document_start
        self.token_count = 0
        self._tokens: list[Array] = []
        self._ends: list[int] = []
        self._document_ids: list[int] = []
        self._documents: list[Document] = []
        self._positions: list[Array] = []
        self._features: list[Array] = []
        self._scores: list[Array] = []

    @property
    def document_end(self) -> int:
        return self.document_start + len(self._documents)

    def append(self, sequence: ActivationSequence, continues: bool) -> None:
        if not continues:
            self._documents.append(sequence.document)
        self._tokens.append(sequence.tokens)
        self._positions.append(sequence.offsets.astype(np.int64) + self.token_count)
        self._features.append(sequence.features)
        self._scores.append(sequence.scores)
        self.token_count += len(sequence.tokens)
        self._ends.append(self.token_count)
        self._document_ids.append(self.document_end - 1)

    def write(self, directory: Path, policy: LayoutPolicy) -> SegmentEntry:
        name = new_segment_name()
        scores = np.concatenate(self._scores)
        postings = write_postings(
            directory / f"{name}.post",
            self._spec,
            policy,
            self.token_count,
            np.concatenate(self._positions),
            np.concatenate(self._features),
            scores,
        )
        corpus = write_corpus(
            directory / f"{name}.corp",
            self._spec.vocabulary_size,
            np.concatenate(self._tokens),
            np.asarray(self._ends),
            np.asarray(self._document_ids),
            b"".join(document.to_line() for document in self._documents),
        )
        return SegmentEntry(
            token_start=self.token_start,
            token_count=self.token_count,
            event_count=len(scores),
            sequence_count=len(self._ends),
            document_start=self.document_start,
            document_count=len(self._documents),
            postings=postings,
            corpus=corpus,
        )


class IndexWriter:
    def __init__(
        self,
        root: Path,
        spec: IndexSpec,
        layout: LayoutPolicy | None = None,
        commit_segments: int = 1,
    ) -> None:
        if commit_segments < 1:
            raise ValueError("commit_segments must be positive")
        self._directory = IndexDirectory(root)
        self._directory.initialize()
        self._commit_segments = commit_segments
        self._lock = WriterLock(self._directory.lock)
        self._spec = spec
        self._requested_layout = layout
        self._pending: list[SegmentEntry] = []
        self.bytes_written = 0

    def __enter__(self) -> Self:
        self._lock.__enter__()
        try:
            self._manifest = self._recover()
            self._last_document = self._load_last_document()
            self._buffer = self._new_buffer()
        except BaseException:
            self._lock.__exit__(None, None, None)
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if kind is None:
                self.commit()
        finally:
            self._lock.__exit__(kind, value, traceback)

    @property
    def manifest(self) -> Manifest:
        return self._manifest

    def append(self, sequence: ActivationSequence) -> None:
        self._validate(sequence)
        length = len(sequence.tokens)
        limit = self._manifest.layout.segment_tokens
        if length > limit:
            raise InvalidActivationError(
                f"a sequence of {length} tokens does not fit a {limit}-token segment"
            )
        if self._buffer.token_count + length > limit:
            self._flush()
            if len(self._pending) >= self._commit_segments:
                self._publish()
        self._buffer.append(sequence, continues=sequence.document == self._last_document)
        self._last_document = sequence.document

    def extend(self, sequences: Iterable[ActivationSequence]) -> None:
        for sequence in sequences:
            self.append(sequence)

    def commit(self) -> Manifest:
        self._flush()
        if self._pending:
            self._publish()
        return self._manifest

    def _recover(self) -> Manifest:
        if not self._directory.exists():
            manifest = Manifest(0, self._spec, self._requested_layout or LayoutPolicy())
            self.bytes_written += self._directory.publish(manifest)
        manifest = self._directory.load()
        if manifest.spec != self._spec:
            raise IncompatibleIndexError(
                f"{self._directory.root} was built from a different model, SAE or corpus"
            )
        if self._requested_layout not in (None, manifest.layout):
            raise IncompatibleIndexError(
                f"{self._directory.root} uses {manifest.layout}, not {self._requested_layout}"
            )
        self._directory.collect_garbage(manifest)
        return manifest

    def _load_last_document(self) -> Document | None:
        for entry in reversed(self._manifest.segments):
            if entry.document_count:
                corpus = CorpusFile.open(entry.corpus.check_size(self._directory.segments))
                return Document.from_line(corpus.documents.tobytes().splitlines()[-1])
        return None

    def _new_buffer(self) -> _SegmentBuffer:
        entries = [*self._manifest.segments, *self._pending]
        if not entries:
            return _SegmentBuffer(self._spec, 0, 0)
        last = entries[-1]
        return _SegmentBuffer(self._spec, last.token_end, last.document_start + last.document_count)

    def _validate(self, sequence: ActivationSequence) -> None:
        offsets, features, scores = sequence.offsets, sequence.features, sequence.scores
        if int(sequence.tokens.min()) < 0 or (
            int(sequence.tokens.max()) >= self._spec.vocabulary_size
        ):
            raise InvalidActivationError("token identifier is outside the vocabulary")
        if len(scores) == 0:
            return
        if scores.dtype != np.float32:
            raise InvalidActivationError(f"scores must be float32, not {scores.dtype}")
        if not (np.isfinite(scores).all() and (scores > 0).all()):
            raise InvalidActivationError("scores must be finite and positive")
        if int(features.min()) < 0 or int(features.max()) >= self._spec.feature_count:
            raise InvalidActivationError("feature identifier is outside the dictionary")
        if int(offsets[0]) < 0 or int(offsets[-1]) >= len(sequence.tokens):
            raise InvalidActivationError("event offset is outside its sequence")
        if (np.diff(offsets.astype(np.int64)) < 0).any():
            raise InvalidActivationError("event offsets must be sorted")
        identities = offsets.astype(np.int64) * self._spec.feature_count + features
        if len(np.unique(identities)) != len(identities):
            raise InvalidActivationError("duplicate feature and position pair")

    def _flush(self) -> None:
        if self._buffer.token_count == 0:
            return
        entry = self._buffer.write(self._directory.segments, self._manifest.layout)
        self.bytes_written += entry.size
        self._pending.append(entry)
        self._buffer = self._new_buffer()

    def _publish(self) -> None:
        manifest = self._manifest.advance((*self._manifest.segments, *self._pending))
        self.bytes_written += self._directory.publish(manifest)
        self._manifest = manifest
        self._pending = []


def build_index(
    root: Path,
    source: ActivationSource,
    layout: LayoutPolicy | None = None,
    commit_segments: int = 1,
) -> Manifest:
    with IndexWriter(root, source.spec, layout, commit_segments) as writer:
        writer.extend(source.sequences(writer.manifest.sequence_count))
    return writer.manifest
