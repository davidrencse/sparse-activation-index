from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from delphi.latents.cache import LatentCache
from delphi.latents.loader import TensorBuffer

from ..layout import Array
from ..query import FeatureQuery
from ..reader import Snapshot
from ..trace import Trace

_MODULE = "layers.2.mlp"
_ACTIVATION_FLOOR = 1e-5


@dataclass(frozen=True, slots=True)
class DelphiConfig:
    trace: Path
    index: Path
    cache: Path
    splits: tuple[int, ...] = (5, 32, 256)
    requests: int = 20
    seed: int = 17


def _write_native_cache(trace: Trace, root: Path, splits: int) -> float:
    lengths = np.diff(trace.sequence_ends, prepend=0)
    rows = np.repeat(np.arange(trace.sequence_count), lengths)
    columns = np.arange(trace.token_count) - np.repeat(trace.sequence_ends - lengths, lengths)
    tokens = np.zeros((trace.sequence_count, int(lengths.max())), dtype=np.int64)
    tokens[rows, columns] = trace.tokens
    events, slots = np.nonzero(trace.scores > _ACTIVATION_FLOOR)
    locations = np.stack([rows[events], columns[events], trace.features[events, slots]], axis=1)
    cache = LatentCache(model=None, hookpoint_to_sparse_encode={}, batch_size=1)
    cache.width = trace.spec.feature_count
    cache.cache.latent_locations[_MODULE] = torch.from_numpy(locations.astype(np.int64))
    cache.cache.latent_activations[_MODULE] = torch.from_numpy(trace.scores[events, slots])
    cache.cache.tokens[_MODULE] = torch.from_numpy(tokens)
    started = time.perf_counter()
    cache.save_splits(splits, root)
    return time.perf_counter() - started


def _isolated_query(root: Path, feature: int) -> tuple[Array, Array]:
    for path in (root / _MODULE).glob("*.safetensors"):
        start, end = map(int, path.stem.split("_"))
        if start <= feature <= end:
            buffer = TensorBuffer(path.as_posix(), _MODULE, torch.tensor([feature]))
            _, locations, activations = buffer.load_data_per_latent()
            return locations[0].numpy(), activations[0].numpy()
    raise LookupError(f"no split contains feature {feature}")


def _milliseconds(samples: list[float]) -> dict[str, float]:
    return {f"p{q}_ms": float(np.percentile(samples, q)) * 1000 for q in (50, 95)}


def compare_with_delphi(config: DelphiConfig) -> dict[str, Any]:
    snapshot = Snapshot.open(config.index)
    trace = Trace(config.trace, snapshot.manifest.token_count)
    query = FeatureQuery(snapshot)
    counts = snapshot.feature_counts
    generator = np.random.default_rng(config.seed)
    features = generator.choice(np.flatnonzero(counts), config.requests, replace=False).tolist()
    starts = np.concatenate(([0], trace.sequence_ends[:-1]))

    ours = []
    for feature in features:
        query.postings(feature)
        started = time.perf_counter()
        query.postings(feature)
        ours.append(time.perf_counter() - started)
    report: dict[str, Any] = {
        "tokens": trace.token_count,
        "events": snapshot.manifest.event_count,
        "index": {
            "persistent_bytes": snapshot.persistent_bytes(),
            "score_dtype": "float32",
            "isolated_postings": _milliseconds(ours),
        },
        "delphi": [],
    }
    for splits in config.splits:
        root = config.cache / f"splits-{splits}"
        save_seconds = _write_native_cache(trace, root, splits)
        latencies = []
        mismatches = 0
        error = 0.0
        for feature in features:
            _isolated_query(root, feature)
            started = time.perf_counter()
            locations, activations = _isolated_query(root, feature)
            latencies.append(time.perf_counter() - started)
            hits = query.postings(feature)
            kept = hits.scores > _ACTIVATION_FLOOR
            positions = starts[locations[:, 0]] + locations[:, 1]
            if np.array_equal(positions, hits.positions[kept]):
                error = max(error, float(np.abs(activations - hits.scores[kept]).max()))
            else:
                mismatches += 1
        started = time.perf_counter()
        for path in sorted((root / _MODULE).glob("*.safetensors")):
            TensorBuffer(path.as_posix(), _MODULE).load_data_per_latent()
        report["delphi"].append(
            {
                "splits": splits,
                "persistent_bytes": sum(path.stat().st_size for path in (root / _MODULE).iterdir()),
                "score_dtype": "float16",
                "save_seconds": save_seconds,
                "isolated_postings": _milliseconds(latencies),
                "full_iteration_seconds": time.perf_counter() - started,
                "position_mismatches": mismatches,
                "maximum_score_error": error,
            }
        )
    started = time.perf_counter()
    for feature in np.flatnonzero(counts).tolist():
        query.postings(feature)
    report["index"]["full_iteration_seconds"] = time.perf_counter() - started
    return report
