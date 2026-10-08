from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch
from sparsify import SparseCoder

from .config import DEFAULT_SOURCES, ModelConfig, SequencePolicy
from .inference import ActivationExtractor, autoencoder_directory
from .sources import token_sequences


@dataclass(frozen=True, slots=True)
class ParityReport:
    tokens: int
    tokens_with_different_features: int
    differences_at_cutoff_ties: int
    maximum_score_error: float

    @property
    def matches(self) -> bool:
        return self.tokens_with_different_features == self.differences_at_cutoff_ties


def compare_with_sparsify(
    device: torch.device, sequences: int = 64, tolerance: float = 1e-5
) -> ParityReport:
    config = ModelConfig()
    extractor = ActivationExtractor(config, device)
    reference = SparseCoder.load_from_disk(
        autoencoder_directory(config.autoencoder, config.hookpoint), device=device
    ).to(torch.float32)
    selected = list(
        islice(token_sequences(DEFAULT_SOURCES, SequencePolicy(), extractor.tokenize), sequences)
    )
    lengths = torch.tensor([len(sequence.tokens) for sequence in selected])
    padded = torch.zeros(len(selected), int(lengths.max()), dtype=torch.int64)
    for row, sequence in enumerate(selected):
        padded[row, : lengths[row]] = torch.from_numpy(sequence.tokens)

    different = ties = tokens = 0
    error = 0.0
    activations = extractor.activations(padded, lengths)
    for chunk in activations.split(2048):
        features, scores = extractor.autoencoder.encode(chunk)
        with torch.inference_mode():
            expected = reference.encode(chunk)
        ours = _dense(features, scores, extractor.autoencoder.feature_count)
        theirs = _dense(
            expected.top_indices, expected.top_acts, extractor.autoencoder.feature_count
        )
        mismatched = ((ours > 0) != (theirs > 0)).any(dim=1)
        cutoff_gap = (scores.amin(dim=1) - expected.top_acts.amin(dim=1)).abs()
        tokens += len(chunk)
        different += int(mismatched.sum())
        ties += int((mismatched & (cutoff_gap <= tolerance)).sum())
        shared = (ours > 0) & (theirs > 0)
        error = max(error, float((ours - theirs).abs()[shared].max()))
    return ParityReport(tokens, different, ties, float(np.float32(error)))


def _dense(features: torch.Tensor, scores: torch.Tensor, width: int) -> torch.Tensor:
    dense = torch.zeros(len(features), width, device=features.device)
    return dense.scatter_(1, features, scores)
