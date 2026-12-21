# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fixtures: every finding any test's shard delivered must be internally consistent."""

from __future__ import annotations

import importlib
import shutil
import threading

import pytest
import support
from data_quality_toolkit.human1m.writer.validator import RULES

REQUIRED_MODULES = ("pyarrow", "cv2")
REQUIRED_TOOLS = ("ffmpeg", "ffprobe")


def _missing() -> list[str]:
    missing = []
    for name in REQUIRED_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    return [*missing, *(tool for tool in REQUIRED_TOOLS if shutil.which(tool) is None)]


MISSING = _missing()
# The test modules import pyarrow and OpenCV at the top, so without them they must not even be collected.
collect_ignore_glob = ["test_*.py"] if MISSING else []


def pytest_report_header(config):
    if MISSING:
        return f"human1m writer tests skipped: missing {', '.join(MISSING)} (install the human1m extra and ffmpeg)"
    return None


@pytest.fixture(autouse=True)
def finding_contract():
    """Severity, effect and phase agree, locations are zero-based, and a blocked shard is never published."""
    support.ALL_WORLDS.clear()
    yield
    for world in support.ALL_WORLDS:
        for f in world.findings:
            assert f.destination == world.destination
            assert f.severity in ("info", "warning", "error")
            if f.code in RULES and not world.shard.warn:  # the warn policy lowers a registered error to a warning
                # every registered finding is emitted with its registered severity and outcome
                assert f.severity == RULES[f.code].severity, f
                assert (f.phase, f.effect) in RULES[f.code].outcomes, f
            assert f.phase in ("declaration", "observation", "video", "episode_close", "shard_close")
            current = RULES[f.code].version if f.code in RULES else 1
            # The freeze rule is stamped with the comparison version the policy selected, current or legacy.
            assert f.rule_version in ((1, current) if f.code == "tracking.freeze" else (current,))
            if f.severity in ("info", "warning"):  # only an error can refuse input or block publication
                assert f.effect == "continues", f
            else:
                assert f.effect in ("input_rejected", "publication_blocked"), f
            assert f.episode_index is None or f.episode_index >= 0
            if f.effect != "input_rejected":  # a refused frame_index is the caller's attempted value
                assert f.frame_index is None or f.frame_index >= 0
            if f.frame_index is not None:
                assert f.episode_index is not None, f
        if (
            world.blocked()
            and not world.shard._thread.is_alive()
            and not any(f.code == "shard.discard" for f in world.findings)
        ):
            assert world.published is None, world.blocked()
            assert not (world.destination / "meta" / "info.json").exists()
    for world in support.ALL_WORLDS:  # release the workers of a shard the test left open
        if not world.published and world.shard._thread.is_alive():
            closer = threading.Thread(target=world.shard.discard, daemon=True)
            closer.start()
            closer.join(10)
    support.ALL_WORLDS.clear()
