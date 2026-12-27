from __future__ import annotations

import itertools
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import write_random_trace
from sparse_activation_index import (
    DirectoryKind,
    FeatureQuery,
    LayoutPolicy,
    PositionKind,
    Snapshot,
    Trace,
    build_index,
    compact,
)
from sparse_activation_index.kernels import native_available
from sparse_activation_index.verification import scan_feature, verify_against_trace

KERNELS = [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not native_available(), reason="not built")),
]
POLICIES = [
    LayoutPolicy(tokens, directory, positions, peaks)
    for tokens, directory, positions, peaks in itertools.product(
        (40, 200, 1 << 17), DirectoryKind, PositionKind, (False, True)
    )
]


def all_features(trace: Trace) -> np.ndarray:
    return np.arange(trace.spec.feature_count)


@pytest.mark.parametrize("native", KERNELS)
@pytest.mark.parametrize("policy", POLICIES, ids=str)
def test_every_layout_matches_the_trace(
    trace: Trace, tmp_path: Path, policy: LayoutPolicy, native: bool
) -> None:
    build_index(tmp_path / "index", trace, policy)
    report = verify_against_trace(
        Snapshot.open(tmp_path / "index", native), trace, all_features(trace)
    )
    assert report.exact, report
    assert report.events == int(np.sum(trace.scores > 0))


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    sequences=st.integers(1, 30),
    feature_count=st.integers(4, 90),
    segment_tokens=st.integers(12, 400),
    directory=st.sampled_from(DirectoryKind),
    peaks=st.booleans(),
)
def test_random_workloads_match_before_and_after_compaction(
    seed: int,
    sequences: int,
    feature_count: int,
    segment_tokens: int,
    directory: DirectoryKind,
    peaks: bool,
) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        root = Path(name)
        trace = write_random_trace(
            root / "trace",
            seed=seed,
            sequences=sequences,
            feature_count=feature_count,
            maximum_length=12,
        )
        layout = LayoutPolicy(segment_tokens, directory, peaks=peaks)
        build_index(root / "index", trace, layout)
        features = all_features(trace)
        assert verify_against_trace(Snapshot.open(root / "index"), trace, features).exact
        compact(root / "index", LayoutPolicy(segment_tokens * 3, directory, peaks=not peaks))
        assert verify_against_trace(Snapshot.open(root / "index"), trace, features).exact
        del trace


def test_wide_dictionaries_use_wide_keys(make_trace: Callable[..., Trace], tmp_path: Path) -> None:
    trace = make_trace(feature_count=70_000, sequences=12)
    build_index(tmp_path / "index", trace)
    snapshot = Snapshot.open(tmp_path / "index")
    assert snapshot.segments[0].postings.shape.key_dtype == np.dtype("<u4")
    observed = np.unique(trace.features)[-20:]
    assert verify_against_trace(snapshot, trace, observed).exact


@pytest.mark.parametrize("native", KERNELS)
def test_contexts_stay_inside_sequences(trace: Trace, tmp_path: Path, native: bool) -> None:
    build_index(tmp_path / "index", trace, LayoutPolicy(120))
    query = FeatureQuery(Snapshot.open(tmp_path / "index", native))
    feature, radius = 0, 5
    hits = query.top_k(feature, 50)
    windows = query.contexts(feature, hits.positions, radius)
    positions, scores = scan_feature(trace, feature)
    activations = dict(zip(positions.tolist(), scores.tolist(), strict=True))
    starts = np.concatenate(([0], trace.sequence_ends[:-1]))
    for row, center in enumerate(hits.positions):
        sequence = int(np.searchsorted(trace.sequence_ends, center, side="right"))
        for column in range(2 * radius + 1):
            position = int(center) + column - radius
            if starts[sequence] <= position < trace.sequence_ends[sequence]:
                assert windows.tokens[row, column] == trace.tokens[position]
                assert windows.overlay[row, column] == activations.get(position, 0)
            else:
                assert windows.tokens[row, column] == -1
                assert windows.overlay[row, column] == 0


def test_domain_statistics_use_all_eligible_tokens(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace, LayoutPolicy(150))
    query = FeatureQuery(Snapshot.open(tmp_path / "index"))
    domains = np.array([document.domain for document in trace.documents])
    lengths = np.diff(trace.sequence_ends, prepend=0)
    token_documents = np.repeat(trace.sequence_documents, lengths)
    positions, _ = scan_feature(trace, 3)
    for row in query.domain_statistics(3):
        selected = domains[token_documents] == row.domain
        assert row.tokens == int(selected.sum())
        assert row.hits == int(selected[positions].sum())
        hit_documents = np.unique(token_documents[positions])
        assert row.hit_documents == int(np.sum(domains[hit_documents] == row.domain))
        assert row.documents == int(np.sum(domains == row.domain))


def test_token_statistics_match_the_trace(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace, LayoutPolicy(150))
    query = FeatureQuery(Snapshot.open(tmp_path / "index"))
    positions, _ = scan_feature(trace, 0)
    rows = query.token_statistics(0, trace.spec.vocabulary_size)
    assert sum(row.hits for row in rows) == len(positions)
    assert [row.hits for row in rows] == sorted((row.hits for row in rows), reverse=True)
    for row in rows:
        assert row.hits == int(np.sum(trace.tokens[positions] == row.token))
        assert row.occurrences == int(np.sum(trace.tokens == row.token))
        assert row.share_of_hits == row.hits / len(positions)
    assert query.token_statistics(0, 3) == rows[:3]


def test_document_sampling_returns_one_hit_per_document(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace, LayoutPolicy(150))
    snapshot = Snapshot.open(tmp_path / "index")
    query = FeatureQuery(snapshot)
    hits = query.sample_documents(0, 8, seed=4)
    documents = snapshot.sequence_documents[snapshot.sequences_at(hits.positions)]
    assert len(np.unique(documents)) == len(hits) == 8
    assert set(hits.positions) <= set(query.postings(0).positions)


def test_uniform_sampling_is_unbiased_across_segments(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace, LayoutPolicy(100))
    query = FeatureQuery(Snapshot.open(tmp_path / "index"))
    population = query.postings(0).positions
    draws, size = 3000, 10
    observed = np.zeros(len(population))
    for seed in range(draws):
        observed[np.searchsorted(population, query.sample_uniform(0, size, seed).positions)] += 1
    probability = size / len(population)
    deviation = np.sqrt(draws * probability * (1 - probability))
    assert np.abs(observed - draws * probability).max() < 5 * deviation


@pytest.mark.parametrize("native", KERNELS)
def test_empty_index_answers_queries(tmp_path: Path, trace: Trace, native: bool) -> None:
    from sparse_activation_index import IndexWriter

    with IndexWriter(tmp_path / "index", trace.spec):
        pass
    query = FeatureQuery(Snapshot.open(tmp_path / "index", native))
    assert query.count(1) == 0
    assert len(query.top_k(1, 10)) == len(query.sample_uniform(1, 5, 0)) == 0
    assert query.contexts(1, np.empty(0, np.int64), 4).tokens.shape == (0, 9)


def test_out_of_range_queries_are_rejected(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace)
    query = FeatureQuery(Snapshot.open(tmp_path / "index"))
    with pytest.raises(IndexError):
        query.count(trace.spec.feature_count)
    with pytest.raises(IndexError):
        query.contexts(0, np.array([trace.token_count]), 3)
