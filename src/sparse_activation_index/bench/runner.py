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
