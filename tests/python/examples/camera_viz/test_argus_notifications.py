# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ArgusSource's lifecycle notifications, through camera_viz_child.py (the real
ArgusSource over a fake native module)."""

from __future__ import annotations

import os
import signal


def _argus_notes(child):
    return [line for line in child.lines if line.startswith("[argus] ")]


def test_argus_reports_streaming_on_its_first_frame(camera_viz_child):
    child = camera_viz_child("argus", mode="window", env={"CHILD_ARGUS_FRAMES": "1"})
    child.wait_for("EVENT argus.frames")
    child.send_signal(signal.SIGINT)
    code = child.finish()

    assert code == os.EX_OK, child.output
    assert _argus_notes(child) == [
        "[argus] opening cam...",
        "[argus] cam connected",
        "[argus] cam streaming",
    ], child.output


def test_argus_without_frames_reports_connected_only(camera_viz_child):
    child = camera_viz_child("argus", mode="window")
    child.wait_for("EVENT render")
    child.send_signal(signal.SIGINT)
    code = child.finish()

    assert code == os.EX_OK, child.output
    assert _argus_notes(child) == [
        "[argus] opening cam...",
        "[argus] cam connected",
    ], child.output


def test_argus_reports_streaming_again_after_a_restart(camera_viz_child):
    # Started, read and stopped twice: the first frame after each start is
    # announced, and only that one.
    child = camera_viz_child("argus_restart", env={"CHILD_ARGUS_FRAMES": "1"})
    code = child.finish()

    assert code == os.EX_OK, child.output
    assert _argus_notes(child) == [
        "[argus] opening cam...",
        "[argus] cam connected",
        "[argus] cam streaming",
        "[argus] opening cam...",
        "[argus] cam connected",
        "[argus] cam streaming",
    ], child.output
