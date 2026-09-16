from __future__ import annotations

import os
import sys
import time
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from .errors import ConcurrentWriterError, CorruptIndexError

_CHUNK_BYTES = 1 << 22
_REPLACE_ATTEMPTS = 50
_REPLACE_DELAY_SECONDS = 0.02
TEMPORARY_SUFFIX = ".tmp"


@dataclass(frozen=True, slots=True)
class FileRecord:
    name: str
    size: int
    crc32: int

    @classmethod
    def describe(cls, path: Path) -> Self:
        return cls(path.name, path.stat().st_size, file_crc32(path))

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> Self:
        return cls(str(value["name"]), int(value["size"]), int(value["crc32"]))

    def check_size(self, directory: Path) -> Path:
        path = directory / self.name
        actual = path.stat().st_size
        if actual != self.size:
            raise CorruptIndexError(f"{path}: expected {self.size} bytes, found {actual}")
        return path

    def check_content(self, directory: Path) -> None:
        path = self.check_size(directory)
        if file_crc32(path) != self.crc32:
            raise CorruptIndexError(f"{path}: checksum mismatch")


def file_crc32(path: Path) -> int:
    digest = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            digest = zlib.crc32(chunk, digest)
    return digest


def sync_file(path: Path) -> None:
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def sync_directory(path: Path) -> None:
    if sys.platform == "win32":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def replace_file(source: Path, target: Path) -> None:
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            source.replace(target)
        except PermissionError:
            if sys.platform != "win32" or attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_DELAY_SECONDS)
        else:
            break
    sync_directory(target.parent)


def temporary_path(target: Path) -> Path:
    return target.with_name(target.name + TEMPORARY_SUFFIX)


def publish_bytes(target: Path, payload: bytes) -> None:
    staging = temporary_path(target)
    with staging.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(staging, target)


def publish_staged(target: Path) -> None:
    staging = temporary_path(target)
    sync_file(staging)
    replace_file(staging, target)


def remove_unreferenced(directory: Path, referenced: Iterable[str]) -> int:
    keep = set(referenced)
    removed = 0
    for path in directory.iterdir():
        if path.name in keep:
            continue
        try:
            path.unlink()
        except PermissionError:
            continue
        removed += 1
    return removed


class WriterLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._descriptor: int | None = None

    def __enter__(self) -> Self:
        descriptor = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(descriptor)
            raise ConcurrentWriterError(f"{self._path} is held by another writer") from error
        self._descriptor = descriptor
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None
