from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import write_random_trace
from sparse_activation_index import (
    ActivationSequence,
    ConcurrentWriterError,
    CorruptIndexError,
    Document,
    IncompatibleIndexError,
    IndexSpec,
    IndexWriter,
    InvalidActivationError,
    LayoutPolicy,
    Snapshot,
    Trace,
    TraceWriter,
    build_index,
    compact,
)
from sparse_activation_index.verification import verify_against_trace

LAYOUT = LayoutPolicy(200)
CRASH_EXIT_CODE = 86
CRASH_SCRIPT = """
import os, sys
from pathlib import Path
from sparse_activation_index import LayoutPolicy, Trace, build_index, compact

operation, trace_root, index_root, survive = sys.argv[1:]
remaining = int(survive)

def fatal(function):
    def wrapper(*arguments, **options):
        global remaining
        if remaining == 0:
            os._exit(86)
        remaining -= 1
        return function(*arguments, **options)
    return wrapper

os.fsync = fatal(os.fsync)
Path.replace = fatal(Path.replace)
Path.unlink = fatal(Path.unlink)
if operation == "append":
    build_index(Path(index_root), Trace(Path(trace_root)), LayoutPolicy(200))
else:
    compact(Path(index_root), LayoutPolicy(600))
"""


def features_of(trace: Trace) -> np.ndarray:
    return np.arange(0, trace.spec.feature_count, 7)


def run_until_crash(operation: str, trace: Path, index: Path, survive: int) -> int:
    command = [sys.executable, "-c", CRASH_SCRIPT, operation, str(trace), str(index), str(survive)]
    return subprocess.run(command, check=False, timeout=60).returncode


@pytest.mark.parametrize("operation", ["append", "compact"])
@pytest.mark.parametrize("survive", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 21, 34])
def test_process_death_leaves_a_complete_snapshot(
    trace: Trace, tmp_path: Path, operation: str, survive: int
) -> None:
    index = tmp_path / "index"
    prefix = Trace(tmp_path / "trace", trace.token_count // 2)
    build_index(index, prefix if operation == "append" else trace, LAYOUT)
    before = Snapshot.open(index).manifest

    code = run_until_crash(operation, tmp_path / "trace", index, survive)

    assert code in (0, CRASH_EXIT_CODE)
    survivor = Snapshot.open(index)
    survivor.verify_checksums()
    assert survivor.manifest.token_count >= before.token_count
    committed = Trace(tmp_path / "trace", survivor.manifest.token_count)
    assert verify_against_trace(survivor, committed, features_of(trace)).exact
    del survivor

    if operation == "append":
        build_index(index, trace, LAYOUT)
    else:
        compact(index, LayoutPolicy(600))
    recovered = Snapshot.open(index)
    assert verify_against_trace(recovered, trace, features_of(trace)).exact
    referenced = {
        record.name
        for entry in recovered.manifest.segments
        for record in (entry.postings, entry.corpus)
    }
    assert {path.name for path in (index / "segments").iterdir()} == referenced


def test_growth_matches_a_single_build(trace: Trace, tmp_path: Path) -> None:
    for fraction in (0.2, 0.5, 0.9, 1.0):
        prefix = Trace(tmp_path / "trace", int(trace.token_count * fraction))
        build_index(tmp_path / "index", prefix, LAYOUT)
        report = verify_against_trace(Snapshot.open(tmp_path / "index"), prefix, features_of(trace))
        assert report.exact, report


def test_open_snapshot_survives_compaction(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace, LAYOUT)
    pinned = Snapshot.open(tmp_path / "index")
    result = compact(tmp_path / "index", LayoutPolicy(1 << 16))
    assert len(result.manifest.segments) == 1
    assert len(pinned.segments) > 1
    assert verify_against_trace(pinned, trace, features_of(trace)).exact
    assert verify_against_trace(Snapshot.open(tmp_path / "index"), trace, features_of(trace)).exact


def test_failed_append_does_not_publish(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", Trace(tmp_path / "trace", 300), LAYOUT)
    before = Snapshot.open(tmp_path / "index").manifest

    def interrupted() -> None:
        with IndexWriter(tmp_path / "index", trace.spec, commit_segments=1000) as writer:
            writer.extend(trace.sequences(before.sequence_count))
            raise RuntimeError("producer failed")

    with pytest.raises(RuntimeError, match="producer failed"):
        interrupted()
    assert Snapshot.open(tmp_path / "index").manifest == before


def test_second_writer_is_rejected(trace: Trace, tmp_path: Path) -> None:
    with (
        IndexWriter(tmp_path / "index", trace.spec),
        pytest.raises(ConcurrentWriterError),
        IndexWriter(tmp_path / "index", trace.spec),
    ):
        pass


def test_incompatible_append_is_rejected(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace, LAYOUT)
    other = IndexSpec.create(trace.spec.feature_count, trace.spec.vocabulary_size, model="other")
    with pytest.raises(IncompatibleIndexError), IndexWriter(tmp_path / "index", other):
        pass
    with (
        pytest.raises(IncompatibleIndexError),
        IndexWriter(tmp_path / "index", trace.spec, LayoutPolicy(999)),
    ):
        pass


@pytest.mark.parametrize("suffix", ["post", "corp"])
def test_truncation_and_corruption_are_detected(trace: Trace, tmp_path: Path, suffix: str) -> None:
    build_index(tmp_path / "index", trace, LAYOUT)
    victim = next((tmp_path / "index" / "segments").glob(f"*.{suffix}"))
    original = victim.read_bytes()

    victim.write_bytes(original[:-1])
    with pytest.raises(CorruptIndexError):
        Snapshot.open(tmp_path / "index")

    victim.write_bytes(original[:20] + bytes([original[20] ^ 1]) + original[21:])
    with pytest.raises(CorruptIndexError):
        Snapshot.open(tmp_path / "index")

    victim.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(CorruptIndexError):
        Snapshot.open(tmp_path / "index").verify_checksums()


def test_corrupt_manifest_is_detected(trace: Trace, tmp_path: Path) -> None:
    build_index(tmp_path / "index", trace, LAYOUT)
    manifest = max((tmp_path / "index" / "snapshots").iterdir())
    manifest.write_bytes(manifest.read_bytes().replace(b"token_count", b"token_c0unt", 1))
    with pytest.raises(CorruptIndexError):
        Snapshot.open(tmp_path / "index")


@pytest.mark.parametrize(
    ("offsets", "features", "scores"),
    [
        ([0, 0], [1, 1], [1.0, 2.0]),
        ([0], [1], [float("nan")]),
        ([0], [1], [float("inf")]),
        ([0], [1], [0.0]),
        ([0], [10], [1.0]),
        ([0], [-1], [1.0]),
        ([2], [1], [1.0]),
        ([1, 0], [1, 1], [1.0, 1.0]),
    ],
)
def test_invalid_events_are_rejected(
    tmp_path: Path, offsets: list[int], features: list[int], scores: list[float]
) -> None:
    sequence = ActivationSequence(
        Document("a", "prose"),
        np.array([1, 2]),
        np.array(offsets),
        np.array(features),
        np.array(scores, dtype=np.float32),
    )
    with IndexWriter(tmp_path / "index", IndexSpec.create(10, 10)) as writer:
        with pytest.raises(InvalidActivationError):
            writer.append(sequence)
        assert writer.commit().token_count == 0


def test_trace_discards_uncommitted_rows(tmp_path: Path) -> None:
    trace = write_random_trace(tmp_path / "trace")
    document = Document("late", "prose")
    batch = (
        [document],
        np.array([2]),
        np.array([1, 2]),
        np.array([[0, 1, 2, 3], [4, 5, 6, 7]]),
        np.ones((2, trace.events_per_token), np.float32),
    )
    expected = trace.token_count
    del trace
    spec = Trace(tmp_path / "trace").spec
    with TraceWriter(tmp_path / "trace", spec, 4) as writer:
        writer.append(*batch)
    assert Trace(tmp_path / "trace").token_count == expected
    with TraceWriter(tmp_path / "trace", spec, 4) as writer:
        assert writer.token_count == expected
        writer.append(*batch)
        writer.commit()
    assert Trace(tmp_path / "trace").token_count == expected + 2
    assert Trace(tmp_path / "trace").documents[-1] == document
