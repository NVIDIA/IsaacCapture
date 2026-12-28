# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Puts the example's package, the camera package it takes its cameras
from, and the tests' shared helpers on sys.path, and keeps every test from
starting the camera package's viewer."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


_tests_python = Path(__file__).resolve().parents[2]
if str(_tests_python) not in sys.path:
    sys.path.insert(0, str(_tests_python))

from repo_paths import repo_root  # noqa: E402

sys.path.insert(0, str(repo_root() / "examples" / "televiz" / "python"))
# The cameras are opened by the camera package's code.
sys.path.insert(0, str(repo_root() / "examples" / "televiz" / "cameras" / "python"))


@pytest.fixture(autouse=True)
def no_viewer_is_started(monkeypatch):
    """The camera package's viewer opens a window or a headset session and
    attaches to a CloudXR runtime. A test that reaches it fails here
    instead, whatever is installed on the machine it runs on. Its option
    parser stays the real one."""
    from isaaccapture_examples.televiz import cameras

    real = cameras.viewer

    def refuse(argv):
        raise AssertionError(
            f"a test started the camera package's viewer with {argv}: stand "
            "in for cameras.viewer, or plan the run with a tracker"
        )

    def guarded():
        return SimpleNamespace(
            main=refuse, _parse_args=lambda argv: real()._parse_args(argv)
        )

    guarded.real = real  # for the test of which module the viewer is
    monkeypatch.setattr(cameras, "viewer", guarded)


@pytest.fixture(autouse=True)
def cuvslam_counts_as_installed(monkeypatch):
    """Which view a camera list runs, and whether ``--check`` passes a
    stabilized config, depend on cuVSLAM being installed. The tests give
    the same result with and without it: one that is about a machine
    without cuVSLAM says so."""
    from isaaccapture_examples.televiz.pipeline import plan

    monkeypatch.setattr(plan, "tracker_installed", lambda: True)


@pytest.fixture(autouse=True)
def not_on_a_jetson_orin(monkeypatch):
    """The app refuses some headset runs on a Jetson Orin. The tests give the
    same result on every machine, an Orin among them: one that is about that
    rule says which board it runs on."""
    from isaaccapture_examples.televiz import app

    monkeypatch.setattr(app, "_on_jetson_orin", lambda: False)
