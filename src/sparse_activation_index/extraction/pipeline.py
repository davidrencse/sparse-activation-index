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
        initial_tokens = writer.token_count
        sequences = islice(
            token_sequences(sources, policy, extractor.tokenize), writer.sequence_count, None
        )
        background = _BackgroundWriter(writer, commit_batches)
        try:
            for batch in _batches(sequences, token_target - initial_tokens, batch_sequences):
                background.put(_infer(extractor, batch))
        finally:
            background.close()
        return ExtractionReport(
            tokens=writer.token_count,
            sequences=writer.sequence_count,
            documents=writer.document_count,
            added_tokens=writer.token_count - initial_tokens,
            seconds=time.perf_counter() - started,
        )


def _batches(
    sequences: Iterator[TokenSequence], token_budget: int, size: int
) -> Iterator[tuple[TokenSequence, ...]]:
    remaining = token_budget
    if remaining <= 0:
        return
    for batch in batched(sequences, size):
        yield batch
        remaining -= sum(len(sequence.tokens) for sequence in batch)
        if remaining <= 0:
            return


def _infer(extractor: ActivationExtractor, batch: tuple[TokenSequence, ...]) -> TraceBatch:
    lengths = np.array([len(sequence.tokens) for sequence in batch])
    padded = np.zeros((len(batch), int(lengths.max())), dtype=np.int64)
    for row, sequence in enumerate(batch):
        padded[row, : lengths[row]] = sequence.tokens
    features, scores = extractor.extract(torch.from_numpy(padded), torch.from_numpy(lengths))
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("the autoencoder produced nonfinite scores")
    return TraceBatch(
        documents=[sequence.document for sequence in batch],
        lengths=lengths,
        tokens=np.concatenate([sequence.tokens for sequence in batch]),
        features=features.cpu().numpy(),
        scores=scores.cpu().numpy(),
    )
