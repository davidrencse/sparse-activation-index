from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from ..layout import Array
from ..records import Document
from .config import ParquetSource, SequencePolicy

Tokenize = Callable[[list[str]], list[list[int]]]

_READ_ROWS = 2048
_TOKENIZE_DOCUMENTS = 64
_CHARACTERS_PER_TOKEN = 12


@dataclass(frozen=True, slots=True)
class TokenSequence:
    document: Document
    tokens: Array


def read_documents(source: ParquetSource) -> Iterator[tuple[Document, str]]:
    for name in source.files:
        path = hf_hub_download(
            source.dataset.repository,
            name,
            repo_type="dataset",
            revision=source.dataset.revision,
        )
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(_READ_ROWS, columns=source.columns):
                for column, expected in source.equals:
                    batch = batch.filter(pc.equal(batch[column], expected))
                for row in batch.to_pylist():
                    license_name = (
                        row[source.license_column]
                        if source.license_column
                        else source.default_license
                    )
                    if source.licenses and license_name not in source.licenses:
                        continue
                    key = "/".join(row[column] for column in source.key_columns)
                    yield Document(key, source.domain, license_name), row[source.text_column]


def shuffled(
    documents: Iterator[tuple[Document, str]], capacity: int, seed: str
) -> Iterator[tuple[Document, str]]:
    generator = random.Random(seed)
    reservoir: list[tuple[Document, str]] = []
    for item in documents:
        if len(reservoir) < capacity:
            reservoir.append(item)
            continue
        slot = generator.randrange(capacity)
        yield reservoir[slot]
        reservoir[slot] = item
    generator.shuffle(reservoir)
    yield from reservoir


def _digest(payload: bytes) -> bytes:
    return hashlib.blake2b(payload, digest_size=16).digest()


def _tokenized(
    source: ParquetSource, policy: SequencePolicy, tokenize: Tokenize
) -> Iterator[tuple[Document, list[int]]]:
    seen_keys: set[bytes] = set()
    pending: list[tuple[Document, str]] = []

    def drain() -> Iterator[tuple[Document, list[int]]]:
        encoded = tokenize([text for _, text in pending])
        for (document, _), tokens in zip(pending, encoded, strict=True):
            yield document, tokens[: policy.maximum_document_tokens]
        pending.clear()

