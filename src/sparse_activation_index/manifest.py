from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Self

from .errors import CorruptIndexError
from .layout import LayoutPolicy
from .records import IndexSpec
from .storage import FileRecord, publish_bytes, remove_unreferenced

_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class SegmentEntry:
    token_start: int
    token_count: int
    event_count: int
    sequence_count: int
    document_start: int
    document_count: int
    postings: FileRecord
    corpus: FileRecord

    @property
    def token_end(self) -> int:
        return self.token_start + self.token_count

    @property
    def size(self) -> int:
        return self.postings.size + self.corpus.size

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> Self:
        return cls(
            **{
                **value,
                "postings": FileRecord.from_json(value["postings"]),
                "corpus": FileRecord.from_json(value["corpus"]),
            }
        )


@dataclass(frozen=True, slots=True)
class Manifest:
    generation: int
    spec: IndexSpec
    layout: LayoutPolicy
    segments: tuple[SegmentEntry, ...] = ()

    def __post_init__(self) -> None:
        if self.segments and self.segments[0].token_start != 0:
            raise CorruptIndexError("the first segment does not start at token zero")
        for left, right in pairwise(self.segments):
            if (
                right.token_start != left.token_end
                or right.document_start != left.document_start + left.document_count
            ):
                raise CorruptIndexError("segments contain a gap or an overlap")

    @property
    def token_count(self) -> int:
        return self.segments[-1].token_end if self.segments else 0

    @property
    def event_count(self) -> int:
        return sum(segment.event_count for segment in self.segments)

    @property
    def sequence_count(self) -> int:
        return sum(segment.sequence_count for segment in self.segments)

    @property
    def document_count(self) -> int:
        if not self.segments:
            return 0
        return self.segments[-1].document_start + self.segments[-1].document_count

    def advance(
        self, segments: tuple[SegmentEntry, ...], layout: LayoutPolicy | None = None
    ) -> Self:
        return replace(
            self,
            generation=self.generation + 1,
            segments=segments,
            layout=layout or self.layout,
        )

    def encode(self) -> bytes:
        body = {
            "format_version": _FORMAT_VERSION,
            "generation": self.generation,
            "spec": self.spec.to_json(),
            "layout": asdict(self.layout),
            "segments": [asdict(segment) for segment in self.segments],
        }
        return json.dumps(body, separators=(",", ":")).encode()

    @classmethod
    def decode(cls, payload: bytes) -> Self:
        try:
            body = json.loads(payload)
            if body["format_version"] != _FORMAT_VERSION:
                raise CorruptIndexError(f"unsupported manifest version {body['format_version']}")
            return cls(
                int(body["generation"]),
                IndexSpec.from_json(body["spec"]),
                LayoutPolicy.from_json(body["layout"]),
                tuple(SegmentEntry.from_json(entry) for entry in body["segments"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CorruptIndexError("malformed manifest") from error


class IndexDirectory:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.segments = root / "segments"
        self.snapshots = root / "snapshots"
        self.lock = root / "LOCK"
        self._current = root / "CURRENT"

    def initialize(self) -> None:
        self.segments.mkdir(parents=True, exist_ok=True)
        self.snapshots.mkdir(exist_ok=True)

    def exists(self) -> bool:
        return self._current.exists()

    def load(self) -> Manifest:
        name, checksum = self._pointer()
        payload = (self.snapshots / name).read_bytes()
        if zlib.crc32(payload) != checksum:
            raise CorruptIndexError(f"{self.snapshots / name}: checksum mismatch")
        return Manifest.decode(payload)

    def publish(self, manifest: Manifest) -> int:
        payload = manifest.encode()
        name = f"{manifest.generation:012d}.json"
        pointer = f"{name} {zlib.crc32(payload)}\n".encode()
        publish_bytes(self.snapshots / name, payload)
        publish_bytes(self._current, pointer)
        return len(payload) + len(pointer)

    def collect_garbage(self, manifest: Manifest) -> int:
        files = (
            record.name for entry in manifest.segments for record in (entry.postings, entry.corpus)
        )
        removed = remove_unreferenced(self.segments, files)
        return removed + remove_unreferenced(self.snapshots, [self._pointer()[0]])

    def persistent_bytes(self, manifest: Manifest) -> int:
        name, _ = self._pointer()
        metadata = (self.snapshots / name).stat().st_size + self._current.stat().st_size
        return metadata + sum(entry.size for entry in manifest.segments)

    def _pointer(self) -> tuple[str, int]:
        try:
            name, checksum = self._current.read_text("ascii").split()
            return name, int(checksum)
        except ValueError as error:
            raise CorruptIndexError(f"{self._current}: malformed snapshot pointer") from error
