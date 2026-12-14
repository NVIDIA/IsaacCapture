# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synth

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def make_take(tmp_path):
    """Factory ``(spec=None, session="session", episode="episode_0") -> take dir`` under one archive root."""
    archive = tmp_path / "archive"
    archive.mkdir(exist_ok=True)

    def make(spec: synth.Spec | None = None, **kwargs):
        return synth.build_session(archive, spec, **kwargs)

    make.archive = archive  # type: ignore[attr-defined]
    yield make
    synth.set_writable(archive)


@pytest.fixture
def take(make_take):
    return make_take(synth.Spec(frames=12))


@pytest.fixture
def delivery():
    return synth.delivery_dict()


@pytest.fixture
def out_dir(tmp_path) -> Path:
    parent = tmp_path / "exports"
    parent.mkdir()
    return parent / "batch"
