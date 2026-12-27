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


@dataclass(frozen=True, slots=True)
class TokenStatistics:
    token: int
    hits: int
    occurrences: int
    share_of_hits: float

    @property
    def firing_rate(self) -> float:
        return self.hits / self.occurrences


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

    def sample_documents(self, feature: int, size: int, seed: int) -> Hits:
        hits = self.postings(feature)
        documents = self._snapshot.sequence_documents[self._snapshot.sequences_at(hits.positions)]
        _, starts, counts = np.unique(documents, return_index=True, return_counts=True)
        generator = np.random.default_rng(seed)
        chosen = np.sort(
            generator.choice(len(starts), min(size, len(starts)), replace=False, shuffle=False)
        )
        return hits.take(starts[chosen] + generator.integers(counts[chosen]))

    def contexts(self, feature: int, positions: Array, radius: int) -> ContextWindows:
        if radius < 0:
            raise ValueError("radius must not be negative")
        manifest = self._snapshot.manifest
        centers = np.asarray(positions, dtype=np.int64)
        if len(centers) and not (
            int(centers.min()) >= 0 and int(centers.max()) < manifest.token_count
        ):
            raise IndexError("context position is outside the corpus")
        ends = self._snapshot.sequence_ends
        sequences = self._snapshot.sequences_at(centers)
        starts = np.where(sequences > 0, ends[sequences - 1], 0) if len(centers) else centers
        lows = np.maximum(starts, centers - radius)
        highs = np.minimum(ends[sequences], centers + radius + 1)
        order = np.argsort(centers, kind="stable")
        inverse = np.argsort(order, kind="stable")
        tokens, overlay = self._kernel.windows(
            self._feature(feature), centers[order], lows[order], highs[order], radius
        )
        return ContextWindows(centers, lows, highs, tokens[inverse], overlay[inverse])

    def domain_statistics(self, feature: int) -> list[DomainStatistics]:
        table = self._snapshot.domains
        sequences = self._snapshot.sequences_at(self.postings(feature).positions)
        size = len(table.names)
        hits = np.bincount(table.sequence_domains[sequences], minlength=size)
        _, first = np.unique(self._snapshot.sequence_documents[sequences], return_index=True)
        hit_documents = np.bincount(table.sequence_domains[sequences[first]], minlength=size)
        return [
            DomainStatistics(
                name,
                int(hits[code]),
                int(table.token_counts[code]),
                int(hit_documents[code]),
                int(table.document_counts[code]),
            )
            for code, name in enumerate(table.names)
        ]

    def token_statistics(self, feature: int, limit: int) -> list[TokenStatistics]:
        if limit < 0:
            raise ValueError("limit must not be negative")
        hit_tokens = self._snapshot.tokens_at(self.postings(feature).positions)
        tokens, hits = np.unique(hit_tokens, return_counts=True)
        occurrences = self._snapshot.token_counts[tokens]
        order = np.lexsort((tokens, -hits))[:limit]
        return [
            TokenStatistics(
                int(tokens[row]),
                int(hits[row]),
                int(occurrences[row]),
                float(hits[row] / len(hit_tokens)),
            )
            for row in order
        ]

    def _feature(self, feature: int) -> int:
        if not 0 <= feature < self._snapshot.manifest.spec.feature_count:
            raise IndexError(f"feature {feature} is outside the dictionary")
        return feature
