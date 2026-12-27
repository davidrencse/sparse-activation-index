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
        "tokens": [
            {
                **asdict(row),
                "text": tokenizer.decode([row.token]),
                "firing_rate": row.firing_rate,
            }
            for row in query.token_statistics(feature, size)
        ],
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
    parser.add_argument("--peaks", action="store_true")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sai")
    commands = parser.add_subparsers(required=True)

    def add(name: str, handler: Command) -> argparse.ArgumentParser:
        command = commands.add_parser(name)
        command.set_defaults(handler=handler)
        return command

    extract = add("extract", _extract)
    extract.add_argument("trace", type=Path)
    extract.add_argument("--tokens", type=int, default=100_000)
    extract.add_argument("--device", default="auto")

    parity = add("parity", _parity)
    parity.add_argument("--sequences", type=int, default=64)
    parity.add_argument("--device", default="auto")

    build = add("build", _build)
    build.add_argument("trace", type=Path)
    build.add_argument("index", type=Path)
    build.add_argument("--tokens", type=int)
    build.add_argument("--commit-segments", type=int, default=1)
    _add_layout(build)

    compaction = add("compact", _compact)
    compaction.add_argument("index", type=Path)
    _add_layout(compaction)

    inspect = add("inspect", _inspect)
    inspect.add_argument("index", type=Path)

    verify = add("verify", _verify)
    verify.add_argument("trace", type=Path)
    verify.add_argument("index", type=Path)
    verify.add_argument("--features", type=int, default=100)
    verify.add_argument("--seed", type=int, default=0)

    query = add("query", _query)
    query.add_argument("index", type=Path)
    query.add_argument("feature", type=int)
    query.add_argument("--limit", type=int, default=10)
    query.add_argument("--radius", type=int, default=12)
    query.add_argument("--seed", type=int, default=0)

    bench = add("bench", _bench)
    bench.add_argument("trace", type=Path)
    bench.add_argument("workspace", type=Path)
    bench.add_argument("output", type=Path)
    bench.add_argument("--tokens", type=int)
    bench.add_argument("--runs", type=int, default=10)
    bench.add_argument("--requests", type=int, default=300)

    delphi = add("bench-delphi", _delphi)
    delphi.add_argument("trace", type=Path)
    delphi.add_argument("index", type=Path)
    delphi.add_argument("cache", type=Path)
    delphi.add_argument("output", type=Path)

    figure = add("figure", _figure)
    figure.add_argument("summary", type=Path)
    figure.add_argument("output", type=Path)
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = arguments.handler(arguments)
    except (ActivationIndexError, FileNotFoundError, IndexError, ValueError) as error:
        print(f"sai: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
