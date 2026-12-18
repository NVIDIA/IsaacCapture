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

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..sdk.storage import entry_intact, file_digest, key_lock, write_json_durably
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


class ArtifactStore:
    """The published products under one work directory."""

    def __init__(self, work_dir: Path) -> None:
        """Use ``work_dir``; nothing is created until a product is staged."""
        self.root = work_dir / "artifacts"
        self._staging = work_dir / "staging"
        self._locks = work_dir / "locks"
        # Payload files already verified, as (path, size, mtime, digest), so a lookup need not re-read them.
        self._verified: set[tuple[str, int, int, str]] = set()

    def directory(self, episode_id: str, process: str, key: str) -> Path:
        """Where the product of one job is published."""
        return self.root / safe_name(episode_id) / process / key

    def lookup(
        self, episode_id: str, process: str, key: str, outputs: Sequence[str] = ()
    ) -> ArtifactHandle | None:
        """The published product for a key, or None unless it is complete and uncorrupted.

        ``outputs`` are the payload types the process must publish; a product lacking one is not reusable.
        """
        directory = self.directory(episode_id, process, key)
        try:
            manifest = json.loads((directory / MANIFEST_NAME).read_text())
        except (OSError, ValueError):
            return None
        if not self._valid(directory, manifest, key, outputs):
            return None
        return ArtifactHandle(process, key, directory, manifest)

    def _valid(self, directory: Path, manifest: Any, key: str, outputs: Sequence[str]) -> bool:
        """Usable when the manifest names this key, lists every required output and each payload's digest holds."""
        if not isinstance(manifest, dict) or manifest.get("key") != key:
            return False
        payloads = manifest.get("payloads")
        # A manifest without a payload list proves nothing about what was published.
        if not isinstance(payloads, list) or not all(isinstance(p, dict) for p in payloads):
            return False
        if not set(outputs) <= {p.get("type") for p in payloads}:
            return False
        return all(self._payload_intact(directory, p) for p in payloads)

    def _payload_intact(self, directory: Path, payload: Mapping[str, Any]) -> bool:
        """Whether a payload file exists with its recorded size and content digest."""
        return entry_intact(directory, payload, self._verified)

    def stage(self) -> Path:
        """A fresh, empty staging directory on the same filesystem as the store."""
        path = self._staging / uuid.uuid4().hex
        path.mkdir(parents=True)
        return path

    def _key_lock(self, key: str):
        """An exclusive lock for one key, so two publishers of the same product cannot interleave."""
        return key_lock(self._locks, key)

    def prepare(
        self,
        staged: Path,
        *,
        episode_id: str,
        process: str,
        key: str,
        result: ProcessResult,
        outputs: Sequence[str] = (),
        details: Mapping[str, Any],
    ) -> ArtifactHandle:
        """Validate the staged payloads and write the manifest; the handle is rooted at ``staged``.

        Nothing is visible to ``lookup`` until ``commit``. Raises ``ValueError`` for a payload that is missing
        or escapes the directory.
        """
        entries = [self._payload_entry(staged, payload) for payload in result.payloads]
        missing = sorted(set(outputs) - {p.type for p in result.payloads})
        if missing:
            # A process that skips a declared output has not produced what its consumers rely on.
            raise ValueError(f"the process did not publish its declared outputs: {', '.join(missing)}")
        manifest = {
            "key": key,
            "process": process,
            "episode_id": episode_id,
            "payloads": entries,
            "coverage": dict(result.coverage),
            "metadata": dict(result.metadata),
            **details,
        }
        write_json_durably(staged / MANIFEST_NAME, manifest)
        return ArtifactHandle(process, key, staged, manifest)

    def commit(self, prepared: ArtifactHandle, outputs: Sequence[str] = ()) -> ArtifactHandle:
        """Publish a prepared product atomically.

        If another publisher already completed this key, the staged copy is dropped and the existing, identical
        product is returned.
        """
        episode_id = prepared.manifest["episode_id"]
        final = self.directory(episode_id, prepared.process, prepared.key)
        with self._key_lock(prepared.key):
            existing = self.lookup(episode_id, prepared.process, prepared.key, outputs)
            if existing is not None:
                shutil.rmtree(prepared.directory, ignore_errors=True)
                return existing
            final.parent.mkdir(parents=True, exist_ok=True)
            # A leftover directory without a valid manifest is an interrupted publish; it is replaced.
            shutil.rmtree(final, ignore_errors=True)
            os.rename(prepared.directory, final)
        return ArtifactHandle(prepared.process, prepared.key, final, prepared.manifest)

    def publish(self, staged: Path, *, outputs: Sequence[str] = (), **fields: Any) -> ArtifactHandle:
        """``prepare`` then ``commit``."""
        return self.commit(self.prepare(staged, outputs=outputs, **fields), outputs)

    @staticmethod
    def _payload_entry(staged: Path, payload: Payload) -> dict[str, Any]:
        """The manifest record of one payload, after checking it is a real file inside the staging directory."""
        target = (staged / payload.path).resolve()
        if staged.resolve() not in target.parents:
            raise ValueError(f"payload {payload.path!r} is outside the output directory")
        if not target.is_file():
            raise ValueError(f"payload {payload.path!r} was not written")
        return {
            "path": payload.path,
            "type": payload.type,
            "bytes": target.stat().st_size,
            "sha256": file_digest(target),
        }

    def discard(self, staged: Path) -> None:
        """Remove a staging directory that will not be published."""
        shutil.rmtree(staged, ignore_errors=True)
