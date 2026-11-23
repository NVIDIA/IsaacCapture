# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``TeleopSessionConfig`` a view runs under: live, recording or replay."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcap.exceptions import McapError
from mcap.reader import make_reader

from isaaccapture.deviceio import McapRecordingConfig, McapReplayConfig
from isaaccapture.teleop_session_manager import SessionMode, TeleopSessionConfig

from .view import View

APP_NAME = "TeleopViz"


def build_config(
    view: View,
    *,
    record: Path | None = None,
    replay: Path | None = None,
    oxr_session_factory: Callable[[list[str]], Any] | None = None,
) -> TeleopSessionConfig:
    """Live by default; ``record`` also writes an MCAP file, ``replay`` reads one."""
    if replay is not None:
        # A replay opens no OpenXR session. TeleopSession would still start
        # configured plugins, so none are passed.
        return TeleopSessionConfig(
            app_name=APP_NAME,
            pipeline=view.pipeline,
            mode=SessionMode.REPLAY,
            mcap_config=McapReplayConfig(str(replay)),
        )
    return TeleopSessionConfig(
        app_name=APP_NAME,
        pipeline=view.pipeline,
        plugins=view.plugins,
        mcap_config=None if record is None else McapRecordingConfig(str(record)),
        oxr_session_factory=oxr_session_factory,
    )


def replay_frame_count(path: Path) -> int:
    """How many session steps a recording holds.

    Each step reads one message per channel and a replay session never reports
    the end of the file, so the longest channel is the length of the recording.

    Raises:
        ValueError: the file is not MCAP, has no statistics, or has no messages.
    """
    try:
        with open(path, "rb") as stream:
            summary = make_reader(stream).get_summary()
    except McapError as error:
        raise ValueError(f"{path} is not a readable MCAP file") from error
    if summary is None or summary.statistics is None:
        raise ValueError(f"{path} has no MCAP summary to read its length from")
    frames = max(summary.statistics.channel_message_counts.values(), default=0)
    if frames == 0:
        raise ValueError(f"{path} holds no messages")
    return frames
