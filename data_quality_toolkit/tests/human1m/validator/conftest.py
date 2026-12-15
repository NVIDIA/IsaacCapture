# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Validation-level tests need the same optional dependencies as the rest of the writer tests."""

from __future__ import annotations

import importlib
import shutil
import threading

import pytest
import support
import vsupport


def _missing() -> bool:
    for name in ("pyarrow", "cv2"):
        try:
            importlib.import_module(name)
        except ImportError:
            return True
    return any(shutil.which(tool) is None for tool in ("ffmpeg", "ffprobe"))


collect_ignore_glob = ["test_*.py"] if _missing() else []


@pytest.fixture(autouse=True)
def ample_free_space(monkeypatch):
    """Keep the free-space floor independent of the host: report a large disk unless a test overrides it."""
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda path: real(path)._replace(free=2**40))


@pytest.fixture(autouse=True)
def no_leaked_threads():
    """Every shard a test opened is closed: no writer or validator thread outlives the test."""
    before = {t for t in threading.enumerate() if t.name.startswith("human1m-")}
    vsupport.BASELINE = before
    yield
    for world in list(support.ALL_WORLDS):  # a test that stopped early (or failed) leaves its shard open
        findings = world.shard._findings.thread  # a blocked shard keeps its delivery thread until discard
        if world.shard._thread.is_alive() or (
            findings is not None and findings.is_alive() and not world.published
        ):
            try:
                world.shard.discard()
            except Exception:  # noqa: BLE001 - cleanup only
                pass
    leaked = [t for t in threading.enumerate() if t.name.startswith("human1m-") and t not in before]
    for thread in leaked:
        thread.join(2)
    assert not [t.name for t in leaked if t.is_alive()], "a writer thread outlived its test"
