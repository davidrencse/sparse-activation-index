from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .errors import CorruptIndexError
from .layout import Array, CorpusFile, LayoutPolicy, PostingsFile, PostingsShape
from .manifest import IndexDirectory, Manifest, SegmentEntry
from .records import IndexSpec
from .storage import FileRecord, WriterLock, publish_staged, temporary_path
from .writer import fill_peaks, new_segment_name, write_corpus


@dataclass(frozen=True, slots=True)
class CompactionResult:
    manifest: Manifest
    merged_segments: int
    bytes_read: int
    bytes_written: int


def compact(root: Path, layout: LayoutPolicy) -> CompactionResult:
    directory = IndexDirectory(root)
    with WriterLock(directory.lock):
        current = directory.load()
        directory.collect_garbage(current)
        rewrite_all = replace(layout, segment_tokens=current.layout.segment_tokens) != (
            current.layout
        )
        segments: list[SegmentEntry] = []
        merged = bytes_read = bytes_written = 0
        for group in _plan(current.segments, layout.segment_tokens):
            if len(group) == 1 and not rewrite_all:
                segments.extend(group)
                continue
            entry = _merge(directory.segments, current.spec, layout, group)
            segments.append(entry)
            merged += len(group)
            bytes_read += sum(source.size for source in group)
            bytes_written += entry.size
        manifest = current.advance(tuple(segments), layout)
        bytes_written += directory.publish(manifest)
        directory.collect_garbage(manifest)
    return CompactionResult(manifest, merged, bytes_read, bytes_written)


def _plan(entries: Sequence[SegmentEntry], target_tokens: int) -> list[list[SegmentEntry]]:
    groups: list[list[SegmentEntry]] = []
    size = 0
    for entry in entries:
        if groups and size + entry.token_count <= target_tokens:
            groups[-1].append(entry)
            size += entry.token_count
        else:
            groups.append([entry])
            size = entry.token_count
    return groups


def _merge(
    directory: Path, spec: IndexSpec, layout: LayoutPolicy, group: Sequence[SegmentEntry]
) -> SegmentEntry:
    name = new_segment_name()
    return SegmentEntry(
        token_start=group[0].token_start,
        token_count=sum(entry.token_count for entry in group),
        event_count=sum(entry.event_count for entry in group),
        sequence_count=sum(entry.sequence_count for entry in group),
        document_start=group[0].document_start,
        document_count=sum(entry.document_count for entry in group),
        postings=_merge_postings(directory, directory / f"{name}.post", spec, layout, group),
        corpus=_merge_corpora(directory, directory / f"{name}.corp", spec, group),
    )


def _merge_postings(
    directory: Path,
    target: Path,
    spec: IndexSpec,
    layout: LayoutPolicy,
    group: Sequence[SegmentEntry],
) -> FileRecord:
    counts = np.zeros(spec.feature_count, dtype=np.int64)
    for entry in group:
        entry.postings.check_content(directory)
        counts += PostingsFile.open(directory / entry.postings.name).feature_counts()
    token_count = sum(entry.token_count for entry in group)
    keys = np.flatnonzero(counts)
    sparse = layout.uses_sparse_directory(spec.feature_count, len(keys))
    starts = np.concatenate(([0], np.cumsum(counts)))
    shape = PostingsShape(
        feature_count=spec.feature_count,
        key_count=len(keys),
        token_count=token_count,
        event_count=int(starts[-1]),
        position_width=layout.position_width(token_count),
        sparse=sparse,
        peaks=layout.peaks,
    )
    output = PostingsFile.create(temporary_path(target), shape)
    if sparse:
        output.keys[:] = keys
        output.offsets[:-1] = starts[:-1][keys]
        output.offsets[-1] = starts[-1]
    else:
        output.offsets[:] = starts

    cursors = starts[:-1].copy()
    for entry in group:
        source = PostingsFile.open(directory / entry.postings.name)
        destinations = _destinations(source, cursors)
        output.scores[destinations] = source.scores
        output.positions[destinations] = source.positions.astype(np.int64) + (
            entry.token_start - group[0].token_start
        )
        cursors += source.feature_counts()
    if layout.peaks and shape.event_count:
        fill_peaks(output)
    output.flush()
    del output
    _verify_merge(directory, temporary_path(target), starts[:-1], group)
    publish_staged(target)
    return FileRecord.describe(target)


def _destinations(source: PostingsFile, cursors: Array) -> Array:
    counts = source.feature_counts()
    origins = np.cumsum(counts) - counts
    destinations: Array = np.repeat(cursors - origins, counts) + np.arange(source.shape.event_count)
    return destinations


def _verify_merge(
    directory: Path, merged_path: Path, starts: Array, group: Sequence[SegmentEntry]
) -> None:
    merged = PostingsFile.open(merged_path)
    cursors = starts.copy()
    for entry in group:
        source = PostingsFile.open(directory / entry.postings.name)
        destinations = _destinations(source, cursors)
        shift = entry.token_start - group[0].token_start
        if not (
            np.array_equal(
                merged.scores[destinations].view(np.uint32), source.scores.view(np.uint32)
            )
            and np.array_equal(
                merged.positions[destinations], source.positions.astype(np.int64) + shift
            )
        ):
            raise CorruptIndexError(f"{merged_path}: merged postings differ from {entry.postings}")
        cursors += source.feature_counts()


def _merge_corpora(
    directory: Path, target: Path, spec: IndexSpec, group: Sequence[SegmentEntry]
) -> FileRecord:
    for entry in group:
        entry.corpus.check_content(directory)
    corpora = [CorpusFile.open(directory / entry.corpus.name) for entry in group]
    base = group[0].token_start
    return write_corpus(
        target,
        spec.vocabulary_size,
        np.concatenate([corpus.tokens for corpus in corpora]),
        np.concatenate(
            [
                corpus.sequence_ends.astype(np.int64) + entry.token_start - base
                for corpus, entry in zip(corpora, group, strict=True)
            ]
        ),
        np.concatenate([corpus.sequence_documents for corpus in corpora]),
        b"".join(corpus.documents.tobytes() for corpus in corpora),
    )
