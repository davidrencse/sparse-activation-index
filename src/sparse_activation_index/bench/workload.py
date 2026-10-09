from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..layout import Array, DirectoryKind, LayoutPolicy, PositionKind
from ..query import FeatureQuery

CONTEXT_RADIUS = 32
TOP_K = 10
SAMPLE_SIZE = 32
SINGLE_SEGMENT_TOKENS = 1 << 32
SEGMENT_SIZES = (1 << 12, 1 << 14, 1 << 16, 1 << 18)

Operation = Callable[[FeatureQuery, int], object]


def _top_with_contexts(query: FeatureQuery, feature: int) -> object:
    hits = query.top_k(feature, TOP_K)
    return query.contexts(feature, hits.positions, CONTEXT_RADIUS)


OPERATIONS: dict[str, Operation] = {
    "count": lambda query, feature: query.count(feature),
    "top10": lambda query, feature: query.top_k(feature, TOP_K),
    "top10_context": _top_with_contexts,
    "uniform32": lambda query, feature: query.sample_uniform(feature, SAMPLE_SIZE, feature),
    "middle32": lambda query, feature: query.sample_middle(feature, SAMPLE_SIZE, feature),
    "domains": lambda query, feature: query.domain_statistics(feature),
}


@dataclass(frozen=True, slots=True)
class LayoutVariant:
    name: str
    policy: LayoutPolicy
    baseline: str


def layout_variants() -> list[LayoutVariant]:
    kinds = {
        "wide-dense": (DirectoryKind.DENSE, PositionKind.WIDE, False),
        "compact-dense": (DirectoryKind.DENSE, PositionKind.COMPACT, False),
        "compact-adaptive": (DirectoryKind.ADAPTIVE, PositionKind.COMPACT, False),
        "compact-adaptive-peaks": (DirectoryKind.ADAPTIVE, PositionKind.COMPACT, True),
    }
    variants = []
    for tokens in SEGMENT_SIZES:
        for kind, (directory, positions, peaks) in kinds.items():
            if tokens > 1 << 16 and kind == "compact-dense":
                continue
            variants.append(
                LayoutVariant(
                    f"{tokens}-{kind}",
                    LayoutPolicy(tokens, directory, positions, peaks),
                    f"{tokens}-wide-dense",
                )
            )
    single = LayoutPolicy(SINGLE_SEGMENT_TOKENS, DirectoryKind.DENSE, PositionKind.WIDE)
    variants.append(LayoutVariant("single-wide-dense", single, "single-wide-dense"))
    return variants


def select_requests(counts: Array, size: int, seed: int) -> dict[str, Array]:
    generator = np.random.default_rng(seed)
    active = np.flatnonzero(counts)
    strata = {
        "uniform": active,
        "rare": np.flatnonzero((counts >= 1) & (counts < 10)),
        "medium": np.flatnonzero((counts >= 10) & (counts < 1000)),
        "frequent": np.flatnonzero(counts >= 1000),
    }
    requests = {
        name: generator.choice(population, size)
        for name, population in strata.items()
        if len(population)
    }
    requests["hit_weighted"] = generator.choice(
        active, size, p=counts[active] / counts[active].sum()
    )
    return requests
