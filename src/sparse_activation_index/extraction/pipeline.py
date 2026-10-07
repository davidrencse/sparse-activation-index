from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import batched, islice
from pathlib import Path

import numpy as np
import torch

from ..layout import Array
from ..records import Document
from ..trace import TraceWriter
from .config import (
    DEFAULT_MODEL,
    DEFAULT_POLICY,
    DEFAULT_SOURCES,
    ModelConfig,
    ParquetSource,
    SequencePolicy,
    index_spec,
)
from .inference import ActivationExtractor
from .sources import TokenSequence, token_sequences

_QUEUE_BATCHES = 8


@dataclass(frozen=True, slots=True)
class TraceBatch:
    documents: list[Document]
    lengths: Array
    tokens: Array
    features: Array
    scores: Array


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    tokens: int
    sequences: int
    documents: int
    added_tokens: int
    seconds: float


class _BackgroundWriter:
    def __init__(self, writer: TraceWriter, commit_batches: int) -> None:
        self._writer = writer
        self._commit_batches = commit_batches
        self._queue: queue.Queue[TraceBatch | None] = queue.Queue(_QUEUE_BATCHES)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="trace-writer")
        self._thread.start()

    def put(self, batch: TraceBatch) -> None:
        if self._error is None:
            self._queue.put(batch)
        self._raise()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        self._raise()

    def _raise(self) -> None:
        if self._error is not None:
            raise self._error

    def _run(self) -> None:
        written = 0
        while (batch := self._queue.get()) is not None:
            if self._error is not None:
                continue
            try:
                self._writer.append(
                    batch.documents, batch.lengths, batch.tokens, batch.features, batch.scores
                )
                written += 1
                if written % self._commit_batches == 0:
                    self._writer.commit()
            except BaseException as error:
                self._error = error
        if self._error is None:
            try:
                self._writer.commit()
            except BaseException as error:
                self._error = error


def extract_trace(
    root: Path,
    token_target: int,
    device: torch.device,
    batch_sequences: int = 32,
    commit_batches: int = 64,
    model: ModelConfig = DEFAULT_MODEL,
    policy: SequencePolicy = DEFAULT_POLICY,
    sources: tuple[ParquetSource, ...] = DEFAULT_SOURCES,
) -> ExtractionReport:
    started = time.perf_counter()
    extractor = ActivationExtractor(model, device)
    autoencoder = extractor.autoencoder
    spec = index_spec(
        autoencoder.feature_count, extractor.vocabulary_size, autoencoder.k, model, policy, sources
    )
    with TraceWriter(root, spec, autoencoder.k) as writer:
