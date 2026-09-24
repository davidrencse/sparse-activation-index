from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import rank_order
from .layout import Array
from .reader import Snapshot


@dataclass(frozen=True, slots=True)
class Hits:
    positions: Array
    scores: Array

    def __len__(self) -> int:
        return len(self.positions)

    def take(self, indices: Array) -> Hits:
        return Hits(self.positions[indices], self.scores[indices])


@dataclass(frozen=True, slots=True)
class ContextWindows:
    centers: Array
    lows: Array
    highs: Array
    tokens: Array
    overlay: Array


@dataclass(frozen=True, slots=True)
class DomainStatistics:
    domain: str
    hits: int
    tokens: int
    hit_documents: int
    documents: int

    @property
    def rate(self) -> float:
        return self.hits / self.tokens if self.tokens else 0.0


class FeatureQuery:
    def __init__(self, snapshot: Snapshot) -> None:
        self._snapshot = snapshot
        self._kernel = snapshot.kernel

    def count(self, feature: int) -> int:
        return int(self._kernel.counts(self._feature(feature)).sum())

    def postings(self, feature: int) -> Hits:
        return Hits(*self._kernel.gather(self._feature(feature)))

    def top_k(self, feature: int, k: int) -> Hits:
        if k < 0:
            raise ValueError("k must not be negative")
        return Hits(*self._kernel.top_k(self._feature(feature), k))

    def sample_uniform(self, feature: int, size: int, seed: int) -> Hits:
        total = self.count(feature)
        generator = np.random.default_rng(seed)
        ranks = generator.choice(total, min(size, total), replace=False, shuffle=False)
        return Hits(*self._kernel.select(feature, np.sort(ranks)))

    def sample_middle(
        self, feature: int, size: int, seed: int, band: tuple[float, float] = (0.25, 0.75)
    ) -> Hits:
        lower, upper = band
        if not 0 <= lower < upper <= 1:
            raise ValueError(f"invalid rank band: {band}")
        hits = self.postings(feature)
        begin, end = int(np.floor(lower * len(hits))), int(np.ceil(upper * len(hits)))
        population = rank_order(hits.positions, hits.scores)[begin:end]
        generator = np.random.default_rng(seed)
        ranks = generator.choice(
            len(population), min(size, len(population)), replace=False, shuffle=False
        )
        return hits.take(np.sort(population[ranks]))
