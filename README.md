# Sparse Activation Index

[![ci](https://github.com/davidrencse/sparse-activation-index/actions/workflows/ci.yml/badge.svg)](https://github.com/davidrencse/sparse-activation-index/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![C++20](https://img.shields.io/badge/kernel-C%2B%2B20-00599c)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

**A search engine for the internal features of a language model.** Run the model once, index every sparse autoencoder activation, then retrieve any feature's strongest, representative and surrounding examples in microseconds on a CPU, without running the model again.

| Lossless | Compact | Fast | Durable |
|:---:|:---:|:---:|:---:|
| 0 mismatches across 160M events | 6.38 bytes per event, 22.7% below uint32 | 49 µs median top-10 with context | Tested by killing the process mid-write |

<sub>Measured at 10M tokens with a warm cache, using 64K-token segments with peaks. See [Results](#results) for method and [Limitations](#limitations) for scope.</sub>

## Contents

[Motivation](#motivation) · [Research question](#research-question) · [Architecture](#architecture) · [Storage format](#storage-format) · [Query engine](#query-engine) · [Durability](#durability) · [Results](#results) · [Quick start](#quick-start) · [Reproduce](#reproduce) · [Limitations](#limitations) · [Roadmap](#roadmap) · [References](#references)

## Motivation

Models pack more concepts than they have dimensions, so single neurons are hard to interpret [[6]](#ref-6). A sparse autoencoder (SAE) decomposes a model's hidden state into a wide dictionary of features, only a few of which are active on each token [[1]](#ref-1)[[2]](#ref-2). To interpret a feature, a researcher needs to know where it fired, how strongly, and in what context.

The model emits activations in **token order**, but researchers ask for them in **feature order**. At 16 active features per token, 10 million tokens produce 160 million events, and answering a question by scanning them all does not scale. Anthropic describes this data-reorganization problem as a central engineering challenge of scaling interpretability [[3]](#ref-3).

This project treats it as an information retrieval problem: features are the terms, tokens are the documents, and activations are the postings of an inverted index [[8]](#ref-8).

## Research question

> When an activation cache grows in immutable segments, at what segment size and feature occupancy do compact positions and sparse directories pay for themselves in disk space, and what query latency do they cost?

The acceptance rule is fixed in code (`DecisionRule` in [`runner.py`](src/sparse_activation_index/bench/runner.py)). A layout passes when, against uint32 positions with a dense directory at the same segment size, it:

1. uses at least **15% less** total persistent storage,
2. adds at most **20%** to warm p95 latency for top-10 with contexts, judged at the upper end of the 95% interval, and
3. reproduces every event **exactly**, including float32 score bits.

## Architecture

```mermaid
flowchart TB
    subgraph SRC["Data sources, pinned by revision"]
        W["Wikipedia<br/>Parquet"]
        P["Permissive Python code<br/>Parquet"]
    end

    subgraph EXT["Extraction, GPU"]
        T["Shuffle, deduplicate,<br/>tokenize"]
        M["Pythia-70M<br/>truncated at the hook layer"]
        S["Top-16 SAE encoder<br/>32,768 features"]
        T --> M --> S
    end

    subgraph TR["Trace, token order"]
        Q["Bounded queue"]
        R[("Append-only trace")]
        Q --> R
    end

    subgraph IDX["Index, feature order"]
        B["Segment builder"]
        G[("Immutable segments")]
        MF["Snapshot manifest"]
        C["Compactor"]
        B --> G --> MF
        G <--> C
        C --> MF
    end

    subgraph QRY["Query, CPU only"]
        SN["Memory-mapped snapshot"]
        K["C++20 kernel<br/>NumPy fallback"]
        API["Top-k · sampling · contexts<br/>domain statistics"]
        SN --> K --> API
    end

    V["Independent verifier"]

    W --> T
    P --> T
    S --> Q
    R --> B
    MF --> SN
    R --> V
    G --> V
```

The trace separates expensive inference from cheap indexing, so every layout in an experiment replays the same events.

| Component | Responsibility | Module |
|---|---|---|
| Extraction | Deterministic corpus stream, activation hook, SAE encoding | [`extraction/`](src/sparse_activation_index/extraction) |
| Trace | Resumable token-order record of tokens, features and scores | [`trace.py`](src/sparse_activation_index/trace.py) |
| Layout | Binary segment formats and size policy | [`layout.py`](src/sparse_activation_index/layout.py) |
| Writer | Validation, segment construction, incremental commits | [`writer.py`](src/sparse_activation_index/writer.py) |
| Manifest | Atomic snapshots, checksums, garbage collection | [`manifest.py`](src/sparse_activation_index/manifest.py) |
| Compactor | Merges segments one source at a time and verifies before publishing | [`compaction.py`](src/sparse_activation_index/compaction.py) |
| Kernel | Lookup, gather, bounded top-k, rank selection, context windows | [`kernel.cpp`](native/kernel.cpp) |
| Query | Researcher-facing retrieval and sampling | [`query.py`](src/sparse_activation_index/query.py) |
| Verifier | Compares the index with a brute-force scan of the trace | [`verification.py`](src/sparse_activation_index/verification.py) |
| Benchmarks | Paired layout sweep and Delphi baseline | [`bench/`](src/sparse_activation_index/bench) |

### Infrastructure

The system runs on one machine with one writer and any number of readers. It needs no database or service.

```mermaid
flowchart LR
    subgraph GPU["GPU stage, run once"]
        X["sai extract"]
    end
    subgraph DISK["Local disk"]
        T[("trace/")]
        I[("index/<br/>CURRENT · snapshots/ · segments/")]
    end
    subgraph CPU["CPU stage, run on demand"]
        B["sai build"]
        C["sai compact"]
        V["sai verify"]
        R1["Reader process"]
        R2["Reader process"]
    end
    X --> T --> B --> I
    I <--> C
    T --> V
    I --> V
    I -. "shared page cache" .-> R1
    I -. "shared page cache" .-> R2
```

## Storage format

An index is a sequence of immutable segments. Each covers a contiguous token range and never splits a text sequence.

```mermaid
flowchart LR
    subgraph POST["Postings file"]
        direction LR
        H["Header<br/>+ CRC32"] --> K["Keys<br/>sparse only"] --> O["Offsets<br/>uint32"] --> PK["Peaks<br/>optional"] --> SC["Scores<br/>float32"] --> PO["Positions<br/>uint16 or uint32"]
    end
    subgraph CORP["Corpus file"]
        direction LR
        H2["Header<br/>+ CRC32"] --> TK["Tokens"] --> SE["Sequence<br/>ends"] --> SD["Sequence<br/>documents"] --> D["Document<br/>metadata"]
    end
```

All sections are little-endian and 64-byte aligned.

| Decision | Options | Trade-off |
|---|---|---|
| **Positions** | `compact`, `wide` | Local uint16 positions save 2 bytes per event, but only in segments of up to 65,536 tokens |
| **Directory** | `dense`, `sparse`, `adaptive` | Dense gives O(1) lookup. Sparse omits inactive features and needs a binary search |
| **Peaks** | on, off | A per-feature maximum lets top-k skip segments, for 4 bytes per directory entry |

**Break-even.** For a dictionary of $F \le 65{,}536$ features with $U$ active in a segment, and no peaks:

$$\text{dense} = 4(F+1) \qquad \text{sparse} = 6U + 4 \qquad \text{sparse is smaller when } U < \tfrac{2}{3}F$$

The adaptive policy applies this rule to each segment. Small segments activate fewer distinct features, so that is where sparse directories help.

## Query engine

```mermaid
flowchart LR
    F["Feature ID"] --> L["Locate the slice<br/>in each segment"]
    L --> A["Top-k<br/>bounded heap + peak pruning"]
    L --> B["Uniform sample<br/>global rank selection"]
    L --> C["Middle band<br/>full ranking"]
    L --> E["Document-balanced<br/>one hit per document"]
    A --> W["Context windows<br/>tokens + activation overlay"]
    B --> W
    C --> W
    E --> W
```

- **Top-k** orders by score descending, then position ascending, so results are identical under every layout. Peak pruning follows the upper-bound idea behind WAND [[9]](#ref-9).
- **Uniform sampling** draws global ranks across all segments. Drawing equally from each segment would over-represent small posting lists.
- **Middle-band sampling** draws from the middle half of ranked scores, showing typical rather than extreme activations.
- **Document-balanced sampling** stops one repetitive document from dominating a feature's examples.
- **Contexts** are clipped to the sequence the model saw, with the feature's activation overlaid on each token.

## Durability

Publishing follows a write, sync, rename protocol. A reader sees the old snapshot or the new one, never a mixture.

```mermaid
sequenceDiagram
    participant W as Writer
    participant S as segments/
    participant M as snapshots/
    participant C as CURRENT
    participant R as Reader

    W->>S: Write temporary files, fsync, rename
    W->>M: Write manifest, fsync, rename
    W->>C: Replace pointer atomically
    Note over W,C: Commit point
    R->>C: Read pointer
    R->>M: Load manifest, check CRC32
    R->>S: Map segments read-only
    W->>S: Collect unreferenced files
```

- Immutable segments with background merging follow the log-structured merge tradition [[10]](#ref-10).
- A lock file admits one writer. Appends from a different model, SAE or corpus are rejected.
- A crash leaves only unreferenced files, which the next writer removes.
- Fault-injection tests kill the process at 13 different points during both append and compaction, then require the surviving snapshot to match the source data exactly.

## Results

**Setup.** Pythia-70M [[5]](#ref-5), layer 2 MLP output, EleutherAI's 32,768-feature top-16 SAE, on Wikipedia and permissively licensed Python code. Hardware is a Ryzen 5 5600 with 16 GB RAM on Windows 11. Layout order is randomized in every run, the cache is warm, and intervals are 95% bootstrap intervals over paired runs.

| Sweep | Tokens | Events | Documents | Process runs | Requests per traffic class |
|---|---:|---:|---:|---:|---:|
| 1M | 999,815 | 15,997,040 | 862 | 10 | 200 |
| 10M | 9,999,835 | 159,997,360 | 9,133 | 6 | 150 |

All 16 layouts matched the source data exactly at both scales.

### Layout trade-off at 10M tokens

![Bytes per event and p95 latency for each layout at 10M tokens](results/tradeoff-10m.png)

| Segment | Layout | Bytes/event | Storage saved | p95 (µs) | p95 change [95% interval] | Passes |
|---:|---|---:|---:|---:|---:|:---:|
| 4K | compact, dense | 8.20 | 19.6% | 243.8 | −11% [−21%, −4%] | **Yes** |
| 4K | compact, adaptive | 7.27 | 28.7% | 522.4 | +91% [+67%, +107%] | No |
| 16K | compact, dense | 6.64 | 23.2% | 140.0 | +12% [−2%, +27%] | No |
| 16K | compact, adaptive | 6.64 | 23.2% | 152.4 | +27% [+9%, +44%] | No |
| 64K | compact, dense | 6.26 | 24.2% | 80.1 | +5% [−7%, +19%] | **Yes** |
| 64K | compact, adaptive | 6.26 | 24.2% | 71.0 | −4% [−9%, +2%] | **Yes** |
| 64K | **compact, adaptive, peaks** | **6.38** | **22.7%** | **54.3** | **−26% [−31%, −22%]** | **Yes** |
| 256K | adaptive, peaks | 8.19 | −0.3% | 54.6 | −15% [−22%, −7%] | No |

Each change is relative to uint32 positions with a dense directory at the same segment size, so passing does not make a layout fast overall. Selected layouts are shown; the full sweep is in [`layouts-10m.json`](results/layouts-10m.json).

**Recommendation: 64K-token segments, compact positions, adaptive directory, peaks on** (`--peaks`).

1. **Fill the uint16 range.** 64K-token segments are the smallest layout at both scales. Beyond them, positions need 32 bits and the saving disappears.
2. **Peaks pay off at scale.** They add 2% to storage and make p95 faster than the uint32 baseline in all six runs. When features are drawn in proportion to their hits, top-10 p95 falls from 1,706 µs to 126 µs.
3. **Fan-out is the main cost of small segments.** At 4K tokens the index has 2,509 segments, and sparse directories nearly double p95 because each segment needs a binary search. Opening the index takes seconds rather than milliseconds.
4. **Conclusions shift with scale.** The 16K layouts pass at 1M tokens and miss at 10M.

The last 10M run overlapped with other light work on the machine and shows higher latency for several layouts. It is included.

### Layout trade-off at 1M tokens

![Bytes per event and p95 latency for each layout and segment size](results/tradeoff-1m.png)

| Segment | Layout | Bytes/event | Storage saved | p95 change [95% interval] | Passes |
|---:|---|---:|---:|---:|:---:|
| 4K | compact, dense | 8.20 | 19.6% | +5% [−19%, +28%] | No |
| 4K | compact, adaptive | 7.27 | 28.7% | +25% [+1%, +44%] | No |
| 16K | compact, dense | 6.64 | 23.1% | +3% [0%, +8%] | **Yes** |
| 16K | compact, adaptive | 6.64 | 23.2% | +4% [0%, +7%] | **Yes** |
| 64K | **compact, dense** | **6.26** | **24.2%** | +1% [−11%, +13%] | **Yes** |
| 64K | compact, adaptive | 6.26 | 24.2% | +6% [−11%, +26%] | No |
| 64K | compact, adaptive, peaks | 6.39 | 22.6% | −7% [−17%, +1%] | **Yes** |
| 256K | adaptive | 8.16 | 0.0% | −1% [−7%, +4%] | No |

Selected layouts are shown. The full sweep of 16 is in [`layouts-1m.json`](results/layouts-1m.json).

The 64K adaptive and dense layouts are effectively identical here. The adaptive row misses the rule only because its interval is wide.

### Latency by operation

1M tokens, 64K compact dense layout, features drawn uniformly from active features.

| Operation | p50 (µs) | p95 (µs) |
|---|---:|---:|
| Count | 3.1 | 3.3 |
| Top-10 | 7.1 | 10.2 |
| Top-10 with 65-token contexts | 41.7 | 51.6 |
| Uniform sample of 32 | 45.0 | 50.5 |
| Middle-band sample of 32 | 60.1 | 116.2 |
| Domain statistics | 28.8 | 57.2 |

Operations that read a whole posting list grow with its length. When features are drawn in proportion to their hits, middle-band p95 reaches 10.2 ms.

### Compared with Delphi

Measured at 1M tokens. [Delphi](https://github.com/EleutherAI/delphi) [[4]](#ref-4) is EleutherAI's pipeline for automated feature interpretation. This baseline calls its own `save_splits` and `TensorBuffer` code, at a pinned commit, on the same events.

| System | Size | Score type | One feature, p50 | All features |
|---|---:|:---:|---:|---:|
| **This index** | **100 MB** | float32 | **0.008 ms** | **0.30 s** |
| Delphi, 5 splits | 171 MB | float16 | 58.9 ms | 1.54 s |
| Delphi, 32 splits | 401 MB | float16 | 14.5 ms | 1.40 s |
| Delphi, 256 splits | 2,310 MB | float16 | 11.4 ms | 4.95 s |

Token positions matched on all 20 features tested. **Read the single-feature column with care:** this index stays open between queries, while Delphi's loader reopens a file for each one. Delphi is designed for iterating over whole splits, so the last column is the fairer comparison. Its size grows with the split count because each split stores a copy of the tokens.

### Case study: feature 19,482

A 20,000-token pilot on the Python standard library found this feature firing six times, always on the letter "D". The 10M-token index, built from different text, tests that guess on 8,113 activations.

| Token | Hits | Occurrences | Share of the feature's hits | Fires on this token |
|---|---:|---:|---:|---:|
| `D` or `␣D` | 7,769 | 7,945 | **95.8%** | **97.8%** |
| `C` or `␣C` | 87 | 9,669 | 1.1% | 0.9% |
| `d` or `␣d` | 85 | 10,547 | 1.0% | 0.8% |
| `E` or `␣E` | 37 | 5,260 | 0.5% | 0.7% |
| `B` or `␣B` | 3 | 10,661 | 0.0% | 0.0% |

The feature is a precise detector of the capital "D" token, with or without a leading space. "D" accounts for 91.3% of its hits in Python and 98.5% in Wikipedia. It is specific to case and largely ignores neighboring letters. Its other hits are weak, averaging 0.33 against 0.90 on "D". This is correlational evidence and makes no causal claim.

### Extraction check

On 16,001 tokens, the encoder selects the same features as EleutherAI's [Sparsify](https://github.com/EleutherAI/sparsify) for every token, with a maximum score difference of 0.0.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and a C++20 compiler.

```bash
git clone https://github.com/davidrencse/sparse-activation-index
cd sparse-activation-index
uv sync
uv run pytest
```

On Windows with MinGW, set `CMAKE_GENERATOR="MinGW Makefiles"` before `uv sync`.

```python
from pathlib import Path

import numpy as np

from sparse_activation_index import (
    ActivationSequence,
    Document,
    FeatureQuery,
    IndexSpec,
    IndexWriter,
    Snapshot,
)

root = Path("index")
spec = IndexSpec.create(feature_count=32_768, vocabulary_size=50_304, model="demo")

with IndexWriter(root, spec) as writer:
    writer.append(
        ActivationSequence(
            document=Document("doc-0", "wikipedia", "cc-by-sa-3.0"),
            tokens=np.array([510, 14292, 12467]),
            offsets=np.array([0, 1, 2]),
            features=np.array([7, 19_482, 19_482]),
            scores=np.array([0.4, 1.7, 0.9], dtype=np.float32),
        )
    )

query = FeatureQuery(Snapshot.open(root))
hits = query.top_k(19_482, k=10)
windows = query.contexts(19_482, hits.positions, radius=2)
```

## Reproduce

The full pipeline downloads PyTorch, the model, the SAE and about 1.1 GB of datasets. Every model and dataset is pinned to a revision.

```bash
uv sync --all-extras

uv run sai parity
uv run sai extract data/trace --tokens 1000000
uv run sai build data/trace data/index --peaks
uv run sai verify data/trace data/index
uv run sai query data/index 19482

uv run sai bench data/trace data/bench results/layouts-1m.json --tokens 1000000 --requests 200
uv run sai bench-delphi data/trace data/bench/65536-compact-adaptive data/delphi results/delphi-1m.json
uv run sai figure results/layouts-1m.json results/tradeoff-1m.png

uv run sai extract data/trace --tokens 10000000
uv run sai bench data/trace data/bench-10m results/layouts-10m.json --tokens 10000000 --runs 6 --requests 150
uv run sai figure results/layouts-10m.json results/tradeoff-10m.png
```

`extract` and `build` are incremental. Run either again with a larger `--tokens` value and it continues from the last commit.

| Command | Purpose |
|---|---|
| `sai extract` | Run the model and SAE, and write a trace |
| `sai parity` | Compare the encoder with Sparsify |
| `sai build` | Build or extend an index from a trace |
| `sai compact` | Merge segments or change layout |
| `sai inspect` | Show layout, size and counts |
| `sai verify` | Check every event against the trace |
| `sai query` | Retrieve examples and statistics for a feature |
| `sai bench`, `sai bench-delphi`, `sai figure` | Run experiments and draw results |

### Quality gates

- Every combination of directory, position and peak option is compared with a brute-force oracle, on both the native and NumPy kernels.
- Property-based tests generate random workloads and check them before and after compaction.
- Corruption, truncation, concurrent writers, incompatible appends and invalid events each have tests.
- Strict `mypy`, `ruff` and the test suite run in CI on Linux and Windows.

## Limitations

- **One setup.** Results cover one small model, one SAE, one layer and one machine. They may not transfer to other dictionary widths.
- **Warm cache only.** Cold-storage latency has not been measured.
- **Delphi was compared at 1M tokens only.**
- **Comparison scope.** Delphi was tested on 20 features and only on loading postings, not on its interpretation pipeline.
- **Local disk, single writer.** There is no distributed mode, and network filesystems are untested.
- **Scores dominate.** Exact float32 scores take 4 of the 6.38 bytes per event, which limits what position compression alone can save.

## Roadmap

- [x] Incremental index with crash recovery and compaction
- [x] Encoder check against Sparsify
- [x] Layout sweep and Delphi baseline at 1M tokens
- [x] Layout sweep at 10M tokens
- [ ] Controlled cold-cache measurements
- [ ] Delta and bit-packed positions
- [ ] Replication on a second SAE, such as Gemma Scope [[7]](#ref-7)
- [ ] Sampling bias study across top-only, uniform and document-balanced views

## References

BibTeX entries are in [`docs/references.bib`](docs/references.bib).

**Interpretability**

1. <a id="ref-1"></a>H. Cunningham, A. Ewart, L. Riggs, R. Huben, L. Sharkey. [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600). 2023.
2. <a id="ref-2"></a>L. Gao et al. [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093). 2024.
3. <a id="ref-3"></a>Anthropic. [The engineering challenges of scaling interpretability](https://www.anthropic.com/research/engineering-challenges-interpretability).
4. <a id="ref-4"></a>G. Paulo, A. Mallen, C. Juang, N. Belrose. [Automatically Interpreting Millions of Features in Large Language Models](https://arxiv.org/abs/2410.13928). 2024.
5. <a id="ref-5"></a>S. Biderman et al. [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373). 2023.
6. <a id="ref-6"></a>N. Elhage et al. [Toy Models of Superposition](https://arxiv.org/abs/2209.10652). 2022.
7. <a id="ref-7"></a>T. Lieberum et al. [Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2](https://arxiv.org/abs/2408.05147). 2024.

**Retrieval and storage systems**

8. <a id="ref-8"></a>J. Zobel, A. Moffat. [Inverted files for text search engines](https://doi.org/10.1145/1132956.1132959). ACM Computing Surveys 38(2), 2006.
9. <a id="ref-9"></a>A. Z. Broder, D. Carmel, M. Herscovici, A. Soffer, J. Zien. [Efficient query evaluation using a two-level retrieval process](https://doi.org/10.1145/956863.956944). CIKM 2003.
10. <a id="ref-10"></a>P. O'Neil, E. Cheng, D. Gawlick, E. O'Neil. [The log-structured merge-tree (LSM-tree)](https://doi.org/10.1007/s002360050048). Acta Informatica 33(4), 1996.

**Further reading:** Anthropic's [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/) and [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/), and the [SAELens](https://github.com/decoderesearch/SAELens) library.

## Citation

Use GitHub's **Cite this repository** button, or see [`CITATION.cff`](CITATION.cff).

## License

Released under the [Apache License 2.0](LICENSE). Models and datasets keep their own licenses.
