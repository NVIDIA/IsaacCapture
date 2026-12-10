# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspection of a closed MP4 in place: decoded frame count, size, codec and encoder-setting evidence."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..schema import MAX_CRF, MAX_GOP
from .checks import Issue

_FOURCC_CODEC = {"avc1": "h264", "h264": "h264", "x264": "h264", "hev1": "h265", "hvc1": "h265", "hevc": "h265"}
_CRF = re.compile(rb"crf=(\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class MediaInfo:
    """What decoding a closed MP4 established."""

    frames: int
    width: int
    height: int
    codec: str | None
    fps: float
    start: float | None = None
    end: float | None = None


def probe(path: Path) -> MediaInfo:
    """Decode every frame of ``path``; raise ``OSError`` when the file is missing or unreadable."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not path.is_file() or not capture.isOpened():
            raise OSError(f"cannot open {path.name}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        code = int(capture.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).lower() if code else ""
        frames = 0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            frames += 1
        start, end = _interval(path, frames)
        return MediaInfo(frames, width, height, _FOURCC_CODEC.get(fourcc), fps, start, end)
    finally:
        capture.release()


def _interval(path: Path, frames: int) -> tuple[float | None, float | None]:
    """Presentation start and exclusive end in seconds, or ``(None, None)`` unless every one of ``frames``
    packets has a readable time and duration."""
    if not shutil.which("ffprobe"):
        return None, None
    run = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", str(path),
        ],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    starts: list[float] = []
    ends: list[float] = []
    for line in run.stdout.splitlines():
        parts = line.strip().split(",")
        try:
            pts, duration = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            return None, None
        if not (math.isfinite(pts) and math.isfinite(duration) and duration > 0):
            return None, None
        starts.append(pts)
        ends.append(pts + duration)
    if run.returncode != 0 or len(starts) != frames:
        return None, None
    return min(starts), max(ends)


def encoder_findings(path: Path, video_id: str) -> list[Issue]:
    """GOP and CRF evidence. Evidence that cannot be read is an ``info`` finding, never a pass or a failure."""
    out: list[Issue] = []

    def finding(severity, rule, message):
        blocked = severity == "error"
        return Issue(
            rule, message, severity, "publication_blocked" if blocked else "continues", "video", video_id=video_id
        )

    if shutil.which("ffprobe"):
        run = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "packet=flags", "-of", "csv=p=0", str(path),
            ],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        flags = [line.split(",")[0] for line in run.stdout.splitlines() if line.strip()]
        if run.returncode == 0 and flags:
            gap = longest = 0
            for flag in flags:
                gap = 1 if "K" in flag else gap + 1
                longest = max(longest, gap)
            if longest > MAX_GOP:
                out.append(finding("error", "video.gop", f"keyframe spacing {longest} exceeds {MAX_GOP}"))
        else:
            out.append(finding("warning", "video.gop.unverified", "keyframe spacing could not be read"))
    else:
        out.append(finding("warning", "video.gop.unverified", "ffprobe is not available"))
    with path.open("rb") as handle:
        match = _CRF.search(handle.read(65536))
    if match is None:
        out.append(finding("warning", "video.crf.unverified", "the file carries no encoder CRF setting"))
    elif float(match.group(1)) > MAX_CRF:
        out.append(finding("error", "video.crf", f"CRF {match.group(1).decode()} exceeds {MAX_CRF:g}"))
    return out
