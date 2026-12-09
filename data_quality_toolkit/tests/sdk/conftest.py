# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fixtures: tiny native Zarr v3 episodes built in tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from joint_world import clean_art, clean_artifacts_once, world  # noqa: F401 -- shared joint-quality fixtures
from sdk_support import make_episode


@pytest.fixture
def episode_factory(tmp_path):
    """Return ``make(name, streams)`` that creates an episode directory under tmp_path."""

    def make(name: str, streams: dict[str, np.ndarray]) -> Path:
        """Create one episode directory."""
        return make_episode(tmp_path / name, streams)

    return make


@pytest.fixture
def root(tmp_path):
    """The directory holding the episodes."""
    return tmp_path


@pytest.fixture
def write_manifest(tmp_path):
    """Return ``write(shards)`` that writes dataset.json beside the episode dirs."""

    def write(shards: dict[str, list[str]]) -> Path:
        """Write the manifest and return its path."""
        path = tmp_path / "dataset.json"
        path.write_text(json.dumps({"shards": shards}))
        return path

    return write


@pytest.fixture
def reserve(monkeypatch):
    """Return ``reserve(registry, key)``: make ``key`` absent now and restored to absent at teardown."""

    def reserve_key(registry, key):
        """Register an undo for ``key`` and clear it so a test can register it afresh."""
        monkeypatch.setitem(registry, key, None)
        del registry[key]

    return reserve_key
