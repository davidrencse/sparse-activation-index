from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..records import IndexSpec


@dataclass(frozen=True, slots=True)
class HubRevision:
    repository: str
    revision: str

    def __str__(self) -> str:
        return f"{self.repository}@{self.revision}"


@dataclass(frozen=True, slots=True)
class ModelConfig:
    model: HubRevision = HubRevision(
        "EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
    )
    autoencoder: HubRevision = HubRevision(
        "EleutherAI/sae-pythia-70m-32k", "63999ba8720bb4817d02466d7fe11b887ad4e3cc"
    )
    hookpoint: str = "layers.2.mlp"


@dataclass(frozen=True, slots=True)
class SequencePolicy:
    context_length: int = 256
    minimum_length: int = 16
    maximum_document_tokens: int = 2048
    shuffle_documents: int = 4096
    seed: int = 17

    def __post_init__(self) -> None:
        if not 0 < self.minimum_length <= self.context_length:
            raise ValueError("minimum_length must lie between one and context_length")


@dataclass(frozen=True, slots=True)
class ParquetSource:
    domain: str
    dataset: HubRevision
    files: tuple[str, ...]
    text_column: str
    key_columns: tuple[str, ...]
    license_column: str | None = None
    default_license: str = ""
    equals: tuple[tuple[str, str], ...] = ()
    licenses: tuple[str, ...] = ()

    @property
    def columns(self) -> list[str]:
        names = [self.text_column, *self.key_columns, *(name for name, _ in self.equals)]
        if self.license_column:
            names.append(self.license_column)
        return list(dict.fromkeys(names))


WIKIPEDIA = ParquetSource(
    domain="wikipedia",
    dataset=HubRevision("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"),
    files=("20231101.en/train-00000-of-00041.parquet",),
    text_column="text",
    key_columns=("url",),
    default_license="cc-by-sa-3.0",
)

PYTHON_CODE = ParquetSource(
    domain="python",
    dataset=HubRevision("codeparrot/github-code-clean", "c48d40f9e70f0196f8236901ee35807f7d6c44c0"),
    files=("data/train-00000-of-00880.parquet", "data/train-00001-of-00880.parquet"),
    text_column="code",
    key_columns=("repo_name", "path"),
    license_column="license",
    equals=(("language", "Python"),),
    licenses=("mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0"),
)

DEFAULT_MODEL = ModelConfig()
DEFAULT_POLICY = SequencePolicy()
DEFAULT_SOURCES = (WIKIPEDIA, PYTHON_CODE)


def index_spec(
    feature_count: int,
    vocabulary_size: int,
    events_per_token: int,
    model: ModelConfig,
    policy: SequencePolicy,
    sources: tuple[ParquetSource, ...],
) -> IndexSpec:
    provenance: dict[str, Any] = {
        "model": model.model,
        "tokenizer": model.model,
        "autoencoder": model.autoencoder,
        "hookpoint": model.hookpoint,
        "dtype": "float32",
        "selection": f"positive-top-{events_per_token}",
        "sequences": policy,
        "sources": ";".join(f"{source.dataset}:{','.join(source.files)}" for source in sources),
    }
    return IndexSpec.create(
        feature_count, vocabulary_size, **{key: str(value) for key, value in provenance.items()}
    )
