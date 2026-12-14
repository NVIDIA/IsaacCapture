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
def labels_path(tmp_path) -> Path:
    return tmp_path / "labels.parquet"


@pytest.fixture
def make_take(tmp_path, labels_path):
    """Factory ``(spec=None, session="session", episode="episode_0") -> take dir`` under one archive root.

    Every take built so far contributes its independent hand labels to ``labels_path``."""
    archive = tmp_path / "archive"
    archive.mkdir(exist_ok=True)
    records: list[dict] = []

    def make(spec: synth.Spec | None = None, **kwargs):
        spec = spec or synth.Spec()
        take = synth.build_session(archive, spec, **kwargs)
        if spec.episode_id is not None:
            seen = {r["episode_id"] for r in records}
            if spec.episode_id not in seen:
                records.extend(synth.label_records(spec))
            synth.write_labels(labels_path, records)
        return take

    make.archive = archive  # type: ignore[attr-defined]
    yield make
    synth.set_writable(archive)


@pytest.fixture
def take(make_take):
    return make_take(synth.Spec(frames=12))


@pytest.fixture
def delivery(labels_path):
    return synth.delivery_dict(labels_path)


@pytest.fixture
def out_dir(tmp_path) -> Path:
    parent = tmp_path / "exports"
    parent.mkdir()
    return parent / "batch"
