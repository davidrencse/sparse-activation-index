from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

_SURFACE = "#ffffff"
_TEXT = "#191919"
_MUTED = "#666666"
_GRID = "#e6e6e6"
_STYLES = {
    "wide-dense": ("uint32 positions, dense directory", _MUTED, "s"),
    "compact-dense": ("uint16 positions, dense directory", "#257de0", "o"),
    "compact-adaptive": ("uint16 positions, adaptive directory", "#f47230", "^"),
    "compact-adaptive-peaks": ("adaptive directory with segment peaks", "#00b894", "D"),
}


def _segment_label(prefix: str) -> str:
    return "Single segment" if prefix == "single" else f"{int(prefix) // 1024}K"


def draw_tradeoff(summary_path: Path, target: Path) -> None:
    summary = json.loads(summary_path.read_text("utf-8"))
    metric = summary["decision_rule"]["metric"]
    prefixes = list(dict.fromkeys(layout["name"].split("-", 1)[0] for layout in summary["layouts"]))
    figure = Figure(figsize=(9, 8), dpi=180, facecolor=_SURFACE, layout="constrained")
    storage, latency = figure.subplots(2, 1, sharex=True)
    for kind, (label, color, marker) in _STYLES.items():
        layouts = {
            layout["name"].split("-", 1)[0]: layout
            for layout in summary["layouts"]
            if layout["name"].split("-", 1)[1] == kind
        }
        columns = [prefixes.index(prefix) for prefix in layouts]
        style: dict[str, Any] = {
            "color": color,
            "marker": marker,
            "markersize": 9,
            "markeredgecolor": _SURFACE,
            "markeredgewidth": 1.5,
            "linewidth": 2,
            "label": label,
        }
        storage.plot(columns, [layout["bytes_per_event"] for layout in layouts.values()], **style)
        latency.plot(
