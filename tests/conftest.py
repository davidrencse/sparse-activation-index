from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from sparse_activation_index import Document, IndexSpec, Trace, TraceWriter

EVENTS_PER_TOKEN = 4
VOCABULARY_SIZE = 500


def write_random_trace(
    root: Path,
    *,
    sequences: int = 60,
    feature_count: int = 200,
    seed: int = 0,
    maximum_length: int = 40,
) -> Trace:
    generator = np.random.default_rng(seed)
    spec = IndexSpec.create(feature_count, VOCABULARY_SIZE, model="synthetic")
    popularity = 1 / np.arange(1, feature_count + 1)
    popularity /= popularity.sum()
    with TraceWriter(root, spec, EVENTS_PER_TOKEN) as writer:
        for row in range(sequences):
            length = int(generator.integers(1, maximum_length + 1))
            document = Document(f"doc-{row // 3}", ("prose", "code")[row // 3 % 2], "mit")
            features = np.stack(
                [
                    generator.choice(feature_count, EVENTS_PER_TOKEN, replace=False, p=popularity)
                    for _ in range(length)
                ]
            )
            scores = generator.integers(0, 6, features.shape).astype(np.float32) / 4
            tokens = generator.integers(0, VOCABULARY_SIZE, length)
            writer.append([document], np.array([length]), tokens, features, scores)
        writer.commit()
    return Trace(root)


@pytest.fixture
def make_trace(tmp_path: Path) -> Callable[..., Trace]:
    def factory(**options: int) -> Trace:
        return write_random_trace(tmp_path / "trace", **options)

    return factory


@pytest.fixture
def trace(make_trace: Callable[..., Trace]) -> Trace:
    return make_trace()
