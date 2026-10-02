from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .errors import IncompatibleIndexError
from .kernels import MappedSegment, rank_order
from .layout import Array
from .query import FeatureQuery
from .reader import Snapshot
from .trace import Trace

_SCAN_TOKENS = 1 << 20


@dataclass(frozen=True, slots=True)
class VerificationReport:
    tokens: int
    events: int
    event_mismatches: int
    token_mismatches: int
    boundary_mismatches: int
    features_replayed: int
    query_mismatches: int

    @property
    def exact(self) -> bool:
        return not (
            self.event_mismatches
            or self.token_mismatches
            or self.boundary_mismatches
            or self.query_mismatches
        )


def scan_feature(trace: Trace, feature: int) -> tuple[Array, Array]:
    positions, scores = [], []
    for begin in range(0, trace.token_count, _SCAN_TOKENS):
        window = slice(begin, begin + _SCAN_TOKENS)
        rows, columns = np.nonzero(trace.features[window] == feature)
        values = trace.scores[window][rows, columns]
        kept = values > 0
        positions.append(rows[kept].astype(np.int64) + begin)
        scores.append(values[kept])
    if not positions:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    return np.concatenate(positions), np.concatenate(scores)


def verify_against_trace(
    snapshot: Snapshot, trace: Trace, features: Array, seed: int = 0
) -> VerificationReport:
    if snapshot.manifest.spec != trace.spec:
        raise IncompatibleIndexError("the index and the trace describe different extractions")
    events = event_mismatches = token_mismatches = 0
    for segment, entry in zip(snapshot.segments, snapshot.manifest.segments, strict=True):
        span = slice(entry.token_start, entry.token_end)
        token_mismatches += int(np.sum(trace.tokens[span] != segment.corpus.tokens))
        for expected, actual in _event_windows(trace, segment, span):
            events += len(actual[0])
            if len(expected[0]) != len(actual[0]):
                event_mismatches += max(len(expected[0]), len(actual[0]))
            else:
                event_mismatches += int(
                    np.sum((expected[0] != actual[0]) | (expected[1] != actual[1]))
                )
    boundaries_equal = np.array_equal(
        snapshot.sequence_ends, trace.sequence_ends
    ) and np.array_equal(snapshot.sequence_documents, trace.sequence_documents)
    documents_equal = snapshot.documents == trace.documents
    query = FeatureQuery(snapshot)
    query_mismatches = sum(
        not _queries_match(query, trace, int(feature), seed) for feature in features
    )
    return VerificationReport(
        tokens=snapshot.manifest.token_count,
        events=events,
        event_mismatches=event_mismatches,
        token_mismatches=token_mismatches + abs(trace.token_count - snapshot.manifest.token_count),
        boundary_mismatches=int(not boundaries_equal) + int(not documents_equal),
        features_replayed=len(features),
        query_mismatches=query_mismatches,
    )


def _event_windows(
    trace: Trace, segment: MappedSegment, span: slice
) -> Iterator[tuple[tuple[Array, Array], tuple[Array, Array]]]:
    postings = segment.postings
    features = postings.event_features()
    for begin in range(0, span.stop - span.start, _SCAN_TOKENS):
        end = min(begin + _SCAN_TOKENS, span.stop - span.start)
        chosen = np.flatnonzero((postings.positions >= begin) & (postings.positions < end))
        window = slice(span.start + begin, span.start + end)
        yield (
            _canonical_trace(trace.features[window], trace.scores[window]),
            _canonical_events(
                postings.positions[chosen].astype(np.int64) - begin,
                features[chosen],
                postings.scores[chosen],
            ),
        )


def _canonical_trace(features: Array, scores: Array) -> tuple[Array, Array]:
    rows = np.repeat(np.arange(len(features), dtype=np.uint64), features.shape[1])
    kept = scores.ravel() > 0
    return _canonical_events(rows[kept], features.ravel()[kept], scores.ravel()[kept])


def _canonical_events(positions: Array, features: Array, scores: Array) -> tuple[Array, Array]:
    identities = positions.astype(np.uint64) << np.uint64(32) | features.astype(np.uint64)
    order = np.argsort(identities)
    return identities[order], scores.view(np.uint32)[order]


def _queries_match(query: FeatureQuery, trace: Trace, feature: int, seed: int) -> bool:
    positions, scores = scan_feature(trace, feature)
    ranked = rank_order(positions, scores)
    total = len(positions)
    generator = np.random.default_rng(seed)
    uniform = np.sort(generator.choice(total, min(32, total), replace=False, shuffle=False))
    band = ranked[total // 4 : -(-3 * total // 4)]
    generator = np.random.default_rng(seed)
    middle = np.sort(
        band[generator.choice(len(band), min(32, len(band)), replace=False, shuffle=False)]
    )
    expectations = (
        (query.postings(feature), slice(None)),
        (query.top_k(feature, 10), ranked[:10]),
        (query.sample_uniform(feature, 32, seed), uniform),
        (query.sample_middle(feature, 32, seed), middle),
    )
    return query.count(feature) == total and all(
        np.array_equal(hits.positions, positions[chosen])
        and np.array_equal(hits.scores.view(np.uint32), scores[chosen].view(np.uint32))
        for hits, chosen in expectations
    )
