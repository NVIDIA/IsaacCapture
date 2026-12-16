# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The libx264 camera encoder of a Human-1M take: the native encoder settings plus a bounded keyframe interval."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from egocap.recording.video_writer_backends import (
    FFmpegH264Backend,
    resolve_video_encoder_options,
    validate_ffmpeg_threads,
)

#: Keyframe interval, in frames; the shard writer refuses a video whose keyframes are more than 16 frames apart.
GOP_FRAMES = 15


class BoundedGopH264Backend(FFmpegH264Backend):
    """``FFmpegH264Backend`` that passes ``-g`` to libx264; all else, pipe lifecycle included, is unchanged."""

    def _start(self) -> None:
        self._encoder_args = [*self._encoder_args, "-g", str(GOP_FRAMES)]
        super()._start()


def create_human1m_encoder(
    encoder: str, path: str, width: int, height: int, fps: float, *, source_config: Mapping[str, Any] | None = None
):
    """The camera encoder for ``encoder``: libx264 with a bounded keyframe interval; no other can promise one."""
    if encoder != "ffmpeg_h264":
        raise ValueError(
            f"the Human-1M format needs the ffmpeg_h264 encoder to bound keyframe spacing, not {encoder!r}"
        )
    options = (source_config or {}).get("video_encoder_options")
    resolved = resolve_video_encoder_options(encoder, options)
    return BoundedGopH264Backend(
        path,
        width,
        height,
        fps,
        crf=resolved["crf"],
        preset=resolved["preset"],
        pix_fmt=resolved["pix_fmt"],
        thread_limit=validate_ffmpeg_threads((source_config or {}).get("ffmpeg_threads")),
    )
