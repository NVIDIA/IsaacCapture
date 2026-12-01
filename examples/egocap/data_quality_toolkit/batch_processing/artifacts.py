# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Content-addressed storage for process products.

A product lives at ``<work>/artifacts/<episode>/<process>/<key>/``. The key covers everything that decides the
result, so an identical request resolves to the same immutable directory and a changed one cannot reuse it. A
worker writes into a staging directory on the same filesystem and publishes it with one atomic rename under a
per-key lock; a directory without a valid manifest is never a result.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .episodes import safe_name
from .registry import ArtifactHandle, Payload, ProcessResult

MANIFEST_NAME = "manifest.json"
#: Bump when the manifest layout itself changes; part of every key so older products are not misread.
STORE_REVISION = "store-v1"


def job_key(
    process: str,
    revision: str,
    schema: str,
    options: Mapping[str, Any],
    source_revision: str,
    input_keys: Mapping[str, str],
) -> str:
    """The cache key of one job.

    It covers the process and its implementation and schema revisions, the effective options, the episode's
    source revision and the keys of the prerequisite products actually used. A prerequisite that is rebuilt
    differently therefore changes every key that depends on it.
    """
    canonical = {
        "store": STORE_REVISION,
        "process": process,
        "revision": revision,
        "schema": schema,
        "options": dict(sorted(options.items())),
        "source": source_revision,
        "inputs": dict(sorted(input_keys.items())),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _write_json(path: Path, data: Any) -> None:
    """Write JSON and flush it to stable storage, so a published manifest is never a torn write."""
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())


class ArtifactStore:
    """The published products under one work directory."""

    def __init__(self, work_dir: Path) -> None:
        """Use ``work_dir``; nothing is created until a product is staged."""
        self.root = work_dir / "artifacts"
        self._staging = work_dir / "staging"
        self._locks = work_dir / "locks"

    def directory(self, episode_id: str, process: str, key: str) -> Path:
        """Where the product of one job is published."""
        return self.root / safe_name(episode_id) / process / key

    def lookup(self, episode_id: str, process: str, key: str) -> ArtifactHandle | None:
        """The published product for a key, or None unless its manifest and every payload check out."""
        directory = self.directory(episode_id, process, key)
        try:
            manifest = json.loads((directory / MANIFEST_NAME).read_text())
        except (OSError, ValueError):
            return None
        if not self._valid(directory, manifest, key):
            return None
        return ArtifactHandle(process, key, directory, manifest)

    @staticmethod
    def _valid(directory: Path, manifest: Any, key: str) -> bool:
        """A manifest is usable when it names this key and each payload exists with the recorded size."""
        if not isinstance(manifest, dict) or manifest.get("key") != key:
            return False
        for payload in manifest.get("payloads", []):
            try:
                if (directory / payload["path"]).stat().st_size != payload["bytes"]:
                    return False
            except (OSError, KeyError, TypeError):
                return False
        return True

    def stage(self) -> Path:
        """A fresh, empty staging directory on the same filesystem as the store."""
        path = self._staging / uuid.uuid4().hex
        path.mkdir(parents=True)
        return path

    @contextlib.contextmanager
    def _key_lock(self, key: str) -> Iterator[None]:
        """Hold an exclusive lock for one key, so two publishers of the same product cannot interleave."""
        self._locks.mkdir(parents=True, exist_ok=True)
        with (self._locks / f"{key}.lock").open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def publish(
        self,
        staged: Path,
        *,
        episode_id: str,
        process: str,
        key: str,
        result: ProcessResult,
        details: Mapping[str, Any],
    ) -> ArtifactHandle:
        """Validate the staged payloads, write the manifest and publish the directory atomically.

        If another publisher already completed this key, the staged copy is dropped and the existing, identical
        product is returned. Raises ``ValueError`` for a payload that is missing or escapes the directory.
        """
        entries = [self._payload_entry(staged, payload) for payload in result.payloads]
        manifest = {
            "key": key,
            "process": process,
            "episode_id": episode_id,
            "payloads": entries,
            "coverage": dict(result.coverage),
            "metadata": dict(result.metadata),
            **details,
        }
        _write_json(staged / MANIFEST_NAME, manifest)
        final = self.directory(episode_id, process, key)
        with self._key_lock(key):
            existing = self.lookup(episode_id, process, key)
            if existing is not None:
                shutil.rmtree(staged, ignore_errors=True)
                return existing
            final.parent.mkdir(parents=True, exist_ok=True)
            # A leftover directory without a valid manifest is an interrupted publish; it is replaced.
            shutil.rmtree(final, ignore_errors=True)
            os.rename(staged, final)
        return ArtifactHandle(process, key, final, manifest)

    @staticmethod
    def _payload_entry(staged: Path, payload: Payload) -> dict[str, Any]:
        """The manifest record of one payload, after checking it is a real file inside the staging directory."""
        target = (staged / payload.path).resolve()
        if staged.resolve() not in target.parents:
            raise ValueError(f"payload {payload.path!r} is outside the output directory")
        if not target.is_file():
            raise ValueError(f"payload {payload.path!r} was not written")
        return {"path": payload.path, "type": payload.type, "bytes": target.stat().st_size}

    def discard(self, staged: Path) -> None:
        """Remove a staging directory that will not be published."""
        shutil.rmtree(staged, ignore_errors=True)
