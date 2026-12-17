# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reader tests: the writer-level finding contract of the parent conftest does not apply here.

The reader tests only use the writer to produce shards; they assert on what was published, not on which
findings the writer delivered on the way."""

from __future__ import annotations

import importlib
import shutil

import pytest
import reader_support as rs
import support


def _missing() -> bool:
    """True when a dependency of the shard-writing fixtures (pyarrow, cv2, ffmpeg) is absent."""
    for name in ("pyarrow", "cv2"):
        try:
            importlib.import_module(name)
        except ImportError:
            return True
    return any(shutil.which(tool) is None for tool in ("ffmpeg", "ffprobe"))


# The parent conftest's guard only covers test files in its own directory, and these modules import pyarrow
# at the top, so without it collection would abort the whole session.
collect_ignore_glob = ["test_*.py"] if _missing() else []


@pytest.fixture(autouse=True)
def finding_contract():
    yield


# -- shards the tests share (written once per session through the public writer) ----------------------------
def _null_calibration():
    cal = support.calibration()
    cal["views"][support.MAIN] = None
    cal["extrinsics"]["T_main_wrist_right"] = None
    return cal


RICH_SPECS = [
    rs.EpisodeSpec(
        "ep-a",
        7,
        subtasks=[("wipe", 0.0, 0.1), ("place", 0.1, 0.2), ("wipe", 0.2, 0.5)],
        extra=(rs.EXTR,),
        attributes=[{"quality": 1.5, "tags": ["a", "b"]}, None, {"quality": 2.5, "tags": []}],
    ),
    rs.EpisodeSpec("ep-b", 5, unavailable=(rs.LEFT_CONF, rs.LEFT_MASK), untracked_right=(1, 3), extra=(rs.EXTR,)),
    rs.EpisodeSpec(
        "ep-c",
        6,
        subtasks=[("place", 0.0, 0.1), ("wipe", 0.1, 0.15), ("place", 0.15, 0.5)],
        untracked_right=(0,),
        extra=(rs.EXTR,),
        cal=_null_calibration(),
        attributes=[{"quality": 0.5}, {"tags": ["z"]}, None],
    ),
]
RICH_CONFIG = {
    "calibration_features": {rs.EXTR: {"per_frame": True, "dtype": "float64"}},
    "subtask_columns": {
        "quality": {"type": "float64", "description": "annotator score"},
        "tags": {"type": "list<string>", "description": "free tags"},
    },
}


@pytest.fixture(scope="session")
def rich(tmp_path_factory):
    """Three episodes: T1_T2 with repeated labels, one with unavailable hand fields, one with null calibration."""
    return rs.build_shard(tmp_path_factory.mktemp("rich"), RICH_SPECS, **RICH_CONFIG)


@pytest.fixture(scope="session")
def stereo(tmp_path_factory):
    """Packaging layout with a stereo pair."""
    specs = [rs.EpisodeSpec("s-1", 4), rs.EpisodeSpec("s-2", 3, untracked_right=(2,))]
    return rs.build_shard(tmp_path_factory.mktemp("stereo"), specs, layout="packaging", views=rs.STEREO_VIEWS)


@pytest.fixture(scope="session")
def wrist_only(tmp_path_factory):
    """A shard whose views include neither ``main`` nor ``main_left``."""
    views = [support.WRIST_L, support.WRIST_R]
    return rs.build_shard(tmp_path_factory.mktemp("wrist"), [rs.EpisodeSpec("w-1", 3)], views=views)


@pytest.fixture
def copy_of(tmp_path):
    """A function that copies a shard directory into this test's own directory and returns the copy."""
    import shutil

    def copy(path, name="copy"):
        target = tmp_path / name
        shutil.copytree(path, target)
        return target

    return copy


@pytest.fixture
def mp4_opens(monkeypatch):
    """The list of MP4 paths opened (``open``, ``io.open``, ``os.open``, ``Path.open``) while a test runs."""
    import builtins
    import io
    import os
    from pathlib import Path

    opened: list[str] = []

    def wrap(real):
        def spy(file, *args, **kwargs):
            if str(file).endswith(".mp4"):
                opened.append(str(file))
            return real(file, *args, **kwargs)

        return spy

    monkeypatch.setattr(builtins, "open", wrap(builtins.open))
    monkeypatch.setattr(io, "open", wrap(io.open))
    monkeypatch.setattr(os, "open", wrap(os.open))
    real_path_open = Path.open
    monkeypatch.setattr(
        Path,
        "open",
        lambda self, *a, **k: (
            opened.append(str(self)) if self.suffix == ".mp4" else None,
            real_path_open(self, *a, **k),
        )[1],
    )
    return opened
