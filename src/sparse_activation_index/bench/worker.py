from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import psutil

from ..query import FeatureQuery
from ..reader import Snapshot
from .workload import OPERATIONS


def measure(index: Path, requests_path: Path, output: Path) -> None:
    started = time.perf_counter()
    snapshot = Snapshot.open(index)
    query = FeatureQuery(snapshot)
    results = {"open_seconds": np.array(time.perf_counter() - started)}
    query.domain_statistics(0)
    with np.load(requests_path) as archive:
        requests = {name: archive[name].tolist() for name in archive.files}
    clock = time.perf_counter_ns
    for traffic, features in requests.items():
        for name, operation in OPERATIONS.items():
            for feature in features:
                operation(query, feature)
            latencies = np.empty(len(features), dtype=np.int64)
            for row, feature in enumerate(features):
                begin = clock()
                operation(query, feature)
                latencies[row] = clock() - begin
            results[f"{traffic}/{name}"] = latencies
    memory = psutil.Process().memory_info()
    results["peak_rss_bytes"] = np.array(getattr(memory, "peak_wset", memory.rss))
    np.savez_compressed(output, allow_pickle=False, **results)


if __name__ == "__main__":
    measure(*(Path(argument) for argument in sys.argv[1:4]))
