from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .compaction import compact
from .errors import ActivationIndexError
from .layout import DirectoryKind, LayoutPolicy, PositionKind
from .query import FeatureQuery, Hits
from .reader import Snapshot
from .trace import Trace
from .verification import verify_against_trace
from .writer import build_index

Command = Callable[[argparse.Namespace], dict[str, Any]]


def _extract(arguments: argparse.Namespace) -> dict[str, Any]:
    from .extraction.pipeline import extract_trace

    return asdict(extract_trace(arguments.trace, arguments.tokens, _device(arguments.device)))


def _parity(arguments: argparse.Namespace) -> dict[str, Any]:
    from .extraction.parity import compare_with_sparsify

    report = compare_with_sparsify(_device(arguments.device), arguments.sequences)
    return {**asdict(report), "matches": report.matches}


def _build(arguments: argparse.Namespace) -> dict[str, Any]:
    build_index(
        arguments.index,
        Trace(arguments.trace, arguments.tokens),
        _layout(arguments),
        arguments.commit_segments,
    )
    return _describe(Snapshot.open(arguments.index))


def _compact(arguments: argparse.Namespace) -> dict[str, Any]:
    result = compact(arguments.index, _layout(arguments))
    return {
        "merged_segments": result.merged_segments,
        "bytes_read": result.bytes_read,
        "bytes_written": result.bytes_written,
        **_describe(Snapshot.open(arguments.index)),
    }


def _inspect(arguments: argparse.Namespace) -> dict[str, Any]:
    return _describe(Snapshot.open(arguments.index))


def _verify(arguments: argparse.Namespace) -> dict[str, Any]:
    snapshot = Snapshot.open(arguments.index)
    snapshot.verify_checksums()
    trace = Trace(arguments.trace, snapshot.manifest.token_count)
    active = np.flatnonzero(snapshot.feature_counts)
    generator = np.random.default_rng(arguments.seed)
    features = generator.choice(active, min(arguments.features, len(active)), replace=False)
    report = verify_against_trace(snapshot, trace, features, arguments.seed)
    if not report.exact:
        raise ActivationIndexError(f"verification failed: {report}")
    return {**asdict(report), "exact": report.exact}


def _query(arguments: argparse.Namespace) -> dict[str, Any]:
    from .extraction.config import ModelConfig
    from .extraction.inference import load_tokenizer

    snapshot = Snapshot.open(arguments.index)
    query = FeatureQuery(snapshot)
    tokenizer = load_tokenizer(ModelConfig())
    feature, size, seed = arguments.feature, arguments.limit, arguments.seed

    def render(hits: Hits) -> list[dict[str, Any]]:
        windows = query.contexts(feature, hits.positions, arguments.radius)
        documents = snapshot.sequence_documents[snapshot.sequences_at(hits.positions)]
        rows = []
        for row, position in enumerate(hits.positions):
            tokens = windows.tokens[row]
            center = arguments.radius
            before = [token for token in tokens[:center] if token >= 0]
            after = [token for token in tokens[center + 1 :] if token >= 0]
            document = snapshot.documents[documents[row]]
            rows.append(
                {
                    "position": int(position),
                    "score": float(hits.scores[row]),
                    "token_id": int(tokens[center]),
                    "context": f"{tokenizer.decode(before)}[[{tokenizer.decode([tokens[center]])}]]"
                    f"{tokenizer.decode(after)}",
                    "document": document.key,
                    "domain": document.domain,
                }
            )
        return rows

    count = query.count(feature)
    return {
        "feature": feature,
        "events": count,
        "frequency": count / max(snapshot.manifest.token_count, 1),
        "domains": [{**asdict(row), "rate": row.rate} for row in query.domain_statistics(feature)],
        "strongest": render(query.top_k(feature, size)),
        "middle": render(query.sample_middle(feature, size, seed)),
        "document_balanced": render(query.sample_documents(feature, size, seed)),
    }


def _bench(arguments: argparse.Namespace) -> dict[str, Any]:
    from .bench.runner import BenchmarkConfig, run_benchmark

    summary = run_benchmark(
        BenchmarkConfig(
            trace=arguments.trace,
            workspace=arguments.workspace,
            output=arguments.output,
            tokens=arguments.tokens,
            runs=arguments.runs,
            requests=arguments.requests,
        )
    )
    return {layout["name"]: layout["decision"] for layout in summary["layouts"]}


def _delphi(arguments: argparse.Namespace) -> dict[str, Any]:
    from .bench.delphi import DelphiConfig, compare_with_delphi

    report = compare_with_delphi(DelphiConfig(arguments.trace, arguments.index, arguments.cache))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=1), "utf-8")
    return report


def _figure(arguments: argparse.Namespace) -> dict[str, Any]:
    from .bench.figure import draw_tradeoff

    draw_tradeoff(arguments.summary, arguments.output)
    return {"figure": str(arguments.output)}


def _describe(snapshot: Snapshot) -> dict[str, Any]:
    manifest = snapshot.manifest
    size = snapshot.persistent_bytes()
    return {
        "generation": manifest.generation,
        "layout": asdict(manifest.layout),
        "segments": len(manifest.segments),
        "documents": manifest.document_count,
        "sequences": manifest.sequence_count,
        "tokens": manifest.token_count,
        "events": manifest.event_count,
        "persistent_bytes": size,
        "bytes_per_event": size / max(manifest.event_count, 1),
    }


def _device(name: str) -> Any:
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def _layout(arguments: argparse.Namespace) -> LayoutPolicy:
    return LayoutPolicy(
        arguments.segment_tokens, arguments.directory, arguments.positions, arguments.peaks
    )


def _add_layout(parser: argparse.ArgumentParser) -> None:
    defaults = LayoutPolicy()
    parser.add_argument("--segment-tokens", type=int, default=defaults.segment_tokens)
    parser.add_argument("--directory", type=DirectoryKind, default=defaults.directory)
    parser.add_argument("--positions", type=PositionKind, default=defaults.positions)
