# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cuVSLAM release is named in the fetch script, the guide and the
README, and the tracker is built with that release's Python API."""

from __future__ import annotations

import re
import sys
import types

import pytest
from _app import EXAMPLE_DIR, guide_text

from isaaccapture_examples.televiz import fetch_cuvslam
from isaaccapture_examples.televiz.pipeline.messages import CameraModel, StereoFrame
from isaaccapture_examples.televiz.stages import pose_cuvslam


def _readme() -> str:
    return (EXAMPLE_DIR / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("text", [guide_text, _readme], ids=["guide", "README.md"])
def test_the_docs_name_the_release_the_script_fetches(text):
    """Every page of the guide: a release named on any of them is the pin."""
    assert set(re.findall(r"cuVSLAM/\w+/(?:tag/)?v([\d.]+)", text())) == {
        fetch_cuvslam.CUVSLAM_VERSION
    }


def test_every_sdk_archive_is_of_the_pinned_release_with_a_sha256():
    version = fetch_cuvslam.CUVSLAM_VERSION
    for (target, cuda, ubuntu), (file, sha256) in fetch_cuvslam.SDK_ARCHIVES.items():
        assert target in fetch_cuvslam.TARGET_MACHINE
        assert file.startswith(f"cuvslam-cpp-{version}-{target}-cuda{cuda}.")
        assert file.endswith(f"-ubuntu{ubuntu}.tar.gz")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256)
    assert re.fullmatch(r"[0-9a-f]{40}", fetch_cuvslam.CUVSLAM_COMMIT)


def test_every_wheel_is_of_the_pinned_release_with_a_sha256():
    assert fetch_cuvslam.WHEELS
    for wheel in fetch_cuvslam.WHEELS:
        name = f"cuvslam-{fetch_cuvslam.CUVSLAM_VERSION}+cu{wheel.cuda}-"
        assert wheel.file.startswith(name) and wheel.file.endswith(".whl")
        assert f"cp3{wheel.python[1]}-abi3" in wheel.file
        assert wheel.last_python is None or wheel.last_python >= wheel.python
        machine = fetch_cuvslam.TARGET_MACHINE[wheel.target]
        assert f"manylinux_{wheel.glibc[0]}_{wheel.glibc[1]}_{machine}" in wheel.file
        assert re.fullmatch(r"[0-9a-f]{64}", wheel.sha256)


class _Config:
    def __init__(self):
        self.odometry_mode = None
        self.async_sba = True
        self.sync_mode = False
        self.throttling_time_ms = 0
        self.max_map_size = 300


class _Tracker:
    """Records how make_tracker calls the 17.0.1 constructor."""

    OdometryConfig = _Config
    SlamConfig = _Config
    OdometryMode = types.SimpleNamespace(Multicamera="multicamera")

    def __init__(self, rig, odom_config=None, slam_config=None):
        self.rig, self.odom, self.slam = rig, odom_config, slam_config


@pytest.fixture
def fake_cuvslam(monkeypatch):
    module = types.ModuleType("cuvslam")
    module.Tracker = _Tracker
    module.Camera = types.SimpleNamespace
    module.Pose = lambda rotation, translation: (rotation, translation)
    module.Rig = lambda cameras: cameras
    monkeypatch.setitem(sys.modules, "cuvslam", module)
    # Nothing here needs the real cuBLAS loaded into the test process.
    monkeypatch.setattr(pose_cuvslam, "_cublas_preloaded", True)
    return module


def _frame():
    model = CameraModel(width=640, height=400, fx=300.0, fy=300.0, cx=320.0, cy=200.0)
    return StereoFrame(
        left=None, right=None, timestamp_ns=1, seq=0, left_model=model, baseline_m=0.075
    )


def test_odometry_only_passes_no_slam_config(fake_cuvslam):
    tracker = pose_cuvslam.make_tracker(_frame(), "vo")
    assert tracker.slam is None
    assert tracker.odom.odometry_mode == "multicamera"
    left, right = tracker.rig
    assert right.rig_from_camera == ([0.0, 0.0, 0.0, 1.0], [0.075, 0.0, 0.0])
    assert not hasattr(left, "rig_from_camera")


@pytest.mark.parametrize("sync", [False, True])
def test_slam_keeps_bundle_adjustment_and_loop_closure_on_one_side(fake_cuvslam, sync):
    tracker = pose_cuvslam.make_tracker(_frame(), "slam", sync=sync)
    assert tracker.slam.sync_mode is sync
    assert tracker.odom.async_sba is (not sync)


@pytest.mark.parametrize("sync", [False, True])
def test_slam_keeps_a_small_map_and_spaces_its_loop_closures(fake_cuvslam, sync):
    tracker = pose_cuvslam.make_tracker(_frame(), "slam", sync=sync)
    # cuVSLAM 17.0.1 never returns from pruning a map of 20 keyframes or fewer.
    assert 20 < tracker.slam.max_map_size < 300
    assert tracker.slam.throttling_time_ms > 0


def test_another_cuvslam_api_is_refused_with_the_fetch_command(monkeypatch):
    module = types.ModuleType("cuvslam")
    module.Tracker = type("Tracker", (), {})
    module.__version__ = "18.0.0"
    monkeypatch.setitem(sys.modules, "cuvslam", module)
    with pytest.raises(RuntimeError, match=r"18\.0\.0.*fetch_cuvslam --accept-license"):
        pose_cuvslam.make_tracker(_frame(), "vo")
