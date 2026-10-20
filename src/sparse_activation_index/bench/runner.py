from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from ..compaction import compact
from ..kernels import native_available
from ..layout import Array
from ..reader import Snapshot
from ..trace import Trace
from ..verification import verify_against_trace
from ..writer import build_index
from .workload import LayoutVariant, layout_variants, select_requests

_BUILD_SEGMENT_TOKENS = 1 << 16
_BULK_COMMIT_SEGMENTS = 64
_BOOTSTRAP_DRAWS = 10_000
_PERCENTILES = (50, 95, 99)


@dataclass(frozen=True, slots=True)
class DecisionRule:
    minimum_storage_saving: float = 0.15
    maximum_latency_increase: float = 0.20
    metric: str = "uniform/top10_context"
    percentile: int = 95


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    trace: Path
    workspace: Path
    output: Path
    tokens: int | None = None
    runs: int = 10
    requests: int = 300
    verified_features: int = 20
    seed: int = 17


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    trace = Trace(config.trace, config.tokens)
    variants = layout_variants()
    config.workspace.mkdir(parents=True, exist_ok=True)
    storage = {variant.name: _prepare(config, trace, variant) for variant in variants}
    runs = _measure(config, variants)
    summary = {
        "corpus": {
            "tokens": trace.token_count,
            "events": storage[variants[0].name]["events"],
            "documents": len(trace.documents),
            "provenance": dict(trace.spec.provenance),
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "memory_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "native_kernel": native_available(),
            "cache_state": "warm",
        },
        "runs": config.runs,
        "requests_per_traffic": config.requests,
        "decision_rule": asdict(DecisionRule()),
        "layouts": [
            {
                "name": variant.name,
                "baseline": variant.baseline,
                **storage[variant.name],
                **_summarize(runs[variant.name], runs[variant.baseline]),
                "decision": _decide(variant, storage, runs, DecisionRule()),
            }
            for variant in variants
        ],
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(json.dumps(summary, indent=1), "utf-8")
    return summary


def _prepare(config: BenchmarkConfig, trace: Trace, variant: LayoutVariant) -> dict[str, Any]:
    root = config.workspace / variant.name
    record = config.workspace / f"{variant.name}.json"
    if record.exists():
        result: dict[str, Any] = json.loads(record.read_text("utf-8"))
        if result["tokens"] == trace.token_count:
            return result
        record.unlink()
    if root.exists():
        shutil.rmtree(root)
    started = time.perf_counter()
    single = variant.policy.segment_tokens > trace.token_count
    policy = (
        replace(variant.policy, segment_tokens=_BUILD_SEGMENT_TOKENS) if single else variant.policy
    )
    build_index(root, trace, policy, _BULK_COMMIT_SEGMENTS)
    build_seconds = time.perf_counter() - started
    compaction: dict[str, Any] = {}
    if single:
        started = time.perf_counter()
        merged = compact(root, variant.policy)
        compaction = {
            "compaction_seconds": time.perf_counter() - started,
            "compaction_bytes_written": merged.bytes_written,
        }
    snapshot = Snapshot.open(root)
    generator = np.random.default_rng(config.seed)
    active = np.flatnonzero(snapshot.feature_counts)
    features = generator.choice(active, config.verified_features, replace=False)
    report = verify_against_trace(snapshot, trace, features, config.seed)
    if not report.exact:
        raise RuntimeError(f"{variant.name} is not exact: {report}")
    size = snapshot.persistent_bytes()
    result = {
        "layout": asdict(snapshot.manifest.layout),
        "segments": len(snapshot.segments),
        "tokens": report.tokens,
        "events": report.events,
        "exact": report.exact,
        "persistent_bytes": size,
        "bytes_per_event": size / report.events,
        "build_seconds": build_seconds,
        "build_events_per_second": report.events / build_seconds,
        **compaction,
    }
    record.write_text(json.dumps(result), "utf-8")
    return result


def _measure(
    config: BenchmarkConfig, variants: Sequence[LayoutVariant]
) -> dict[str, list[dict[str, Array]]]:
    snapshot = Snapshot.open(config.workspace / variants[0].name)
    requests_path = config.workspace / "requests.npz"
    np.savez(
        requests_path,
        allow_pickle=False,
        **select_requests(snapshot.feature_counts, config.requests, config.seed),
    )
    del snapshot
    results: dict[str, list[dict[str, Array]]] = {variant.name: [] for variant in variants}
    generator = np.random.default_rng(config.seed)
    for run in range(config.runs):
        for row in generator.permutation(len(variants)):
            name = variants[row].name
            output = config.workspace / f"{name}.run{run}.npz"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sparse_activation_index.bench.worker",
                    str(config.workspace / name),
                    str(requests_path),
                    str(output),
                ],
                check=True,
            )
            with np.load(output) as archive:
                results[name].append({key: archive[key] for key in archive.files})
    return results


def _run_percentiles(runs: list[dict[str, Array]], metric: str, percentile: int) -> Array:
    nanoseconds: Array = np.array([np.percentile(run[metric], percentile) for run in runs])
    return nanoseconds / 1000


def _paired_ratio(candidate: Array, baseline: Array, seed: int = 0) -> dict[str, float]:
    logarithms = np.log(candidate / baseline)
    generator = np.random.default_rng(seed)
    draws = generator.choice(logarithms, (_BOOTSTRAP_DRAWS, len(logarithms))).mean(axis=1)
    low, high = np.exp(np.percentile(draws, (2.5, 97.5)))
    return {"ratio": float(np.exp(logarithms.mean())), "low": float(low), "high": float(high)}


def _summarize(runs: list[dict[str, Array]], baseline: list[dict[str, Array]]) -> dict[str, Any]:
    latency: dict[str, dict[str, Any]] = {}
    for metric in (key for key in runs[0] if "/" in key):
        latency[metric] = {
            f"p{percentile}_us": float(np.median(_run_percentiles(runs, metric, percentile)))
            for percentile in _PERCENTILES
        }
        latency[metric]["p95_vs_baseline"] = _paired_ratio(
            _run_percentiles(runs, metric, 95), _run_percentiles(baseline, metric, 95)
        )
    return {
        "open_seconds": float(np.median([run["open_seconds"] for run in runs])),
        "peak_rss_bytes": int(np.median([run["peak_rss_bytes"] for run in runs])),
        "latency": latency,
    }


def _decide(
    variant: LayoutVariant,
    storage: dict[str, dict[str, Any]],
    runs: dict[str, list[dict[str, Array]]],
    rule: DecisionRule,
) -> dict[str, Any]:
    saving = 1 - (
        storage[variant.name]["persistent_bytes"] / storage[variant.baseline]["persistent_bytes"]
    )
    latency = _paired_ratio(
        _run_percentiles(runs[variant.name], rule.metric, rule.percentile),
        _run_percentiles(runs[variant.baseline], rule.metric, rule.percentile),
    )
    return {
        "storage_saving": saving,
        "latency_ratio": latency,
        "passes": saving >= rule.minimum_storage_saving
        and latency["high"] <= 1 + rule.maximum_latency_increase,
    }
