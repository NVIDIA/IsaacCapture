# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``TeleopSessionConfig`` a view runs under: live, recording or replay."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcap.exceptions import McapError
from mcap.reader import make_reader

from isaaccapture.deviceio import McapRecordingConfig, McapReplayConfig
from isaaccapture.teleop_session_manager import SessionMode, TeleopSessionConfig

from .view import View

APP_NAME = "TeleopViz"
_DEFAULT_PERIOD = 1 / 60  # seconds, for a recording too short to tell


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


@dataclass(frozen=True)
class Recording:
    """How long a recording is, in session steps, and how fast it was made."""

    frames: int
    period: float  # seconds between frames


def read_recording(path: Path) -> Recording:
    """The length and frame period of a recording, from its MCAP summary.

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
    statistics = summary.statistics
    frames = max(statistics.channel_message_counts.values(), default=0)
    if frames == 0:
        raise ValueError(f"{path} holds no messages")
    span = (statistics.message_end_time - statistics.message_start_time) / 1e9
    period = span / (frames - 1) if frames > 1 and span > 0 else _DEFAULT_PERIOD
    return Recording(frames, period)
