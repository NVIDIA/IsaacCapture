# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Puts the example's package, the camera_viz example it takes its cameras
from, and the tests' shared helpers on sys.path."""

import sys
from pathlib import Path

import pytest

_tests_python = Path(__file__).resolve().parents[2]
if str(_tests_python) not in sys.path:
    sys.path.insert(0, str(_tests_python))

from repo_paths import repo_root  # noqa: E402

sys.path.insert(0, str(repo_root() / "examples" / "televiz" / "python"))
# The cameras are opened by the camera_viz example's code.
sys.path.insert(0, str(repo_root() / "examples" / "camera_viz" / "python"))


@pytest.fixture(autouse=True)
def not_on_a_jetson_orin(monkeypatch):
    """The app refuses some headset runs on a Jetson Orin. The tests give the
    same result on every machine, an Orin among them: one that is about that
    rule says which board it runs on."""
    from isaaccapture_examples.televiz import app

    monkeypatch.setattr(app, "_on_jetson_orin", lambda: False)
