from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import Tensor
from transformers import AutoTokenizer, GPTNeoXModel

from .config import HubRevision, ModelConfig

_ENCODE_TOKENS = 4096


@dataclass(frozen=True, slots=True)
class SparseAutoencoder:
    weight: Tensor
    bias: Tensor
    decoder_bias: Tensor
    k: int

    @property
    def feature_count(self) -> int:
        return int(self.weight.shape[0])

    @classmethod
    def load(cls, revision: HubRevision, hookpoint: str, device: torch.device) -> SparseAutoencoder:
        directory = autoencoder_directory(revision, hookpoint)
        config = json.loads((directory / "cfg.json").read_text("utf-8"))
        if config.get("signed") or config.get("transcode") or config.get("skip_connection"):
            raise ValueError("only unsigned top-k autoencoders are supported")
        state = load_file(directory / "sae.safetensors")
        return cls(
            weight=state["encoder.weight"].to(device, torch.float32),
            bias=state["encoder.bias"].to(device, torch.float32),
            decoder_bias=state["b_dec"].to(device, torch.float32),
            k=int(config["k"]),
        )

    @torch.inference_mode()
    def encode(self, activations: Tensor) -> tuple[Tensor, Tensor]:
        scores, features = [], []
        for chunk in activations.split(_ENCODE_TOKENS):
            dense = torch.nn.functional.linear(chunk - self.decoder_bias, self.weight, self.bias)
            top = dense.relu_().topk(self.k, dim=-1)
            scores.append(top.values)
            features.append(top.indices)
        return torch.cat(features), torch.cat(scores)


def autoencoder_directory(revision: HubRevision, hookpoint: str) -> Path:
    for name in ("cfg.json", "sae.safetensors"):
        path = hf_hub_download(
            revision.repository, f"{hookpoint}/{name}", revision=revision.revision
        )
    return Path(path).parent


class ActivationExtractor:
    def __init__(self, config: ModelConfig, device: torch.device) -> None:
        self.device = device
        self.autoencoder = SparseAutoencoder.load(config.autoencoder, config.hookpoint, device)
        self.tokenizer: Any = load_tokenizer(config)
        self._captured: Tensor | None = None
        self._model = self._load_model(config, device)

    @property
    def vocabulary_size(self) -> int:
        return int(self._model.config.vocab_size)

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        if not texts:
            return []
        encoded: list[list[int]] = self.tokenizer(texts, add_special_tokens=False, verbose=False)[
            "input_ids"
