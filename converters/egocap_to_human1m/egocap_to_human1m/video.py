# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Media tools: probe an MP4, decode selected frames from a native take and encode a delivered video once."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

#: Keyframe interval in frames; the shard writer refuses spacing above 16.
GOP_FRAMES = 15
CRF = 12


def tool(name: str) -> str:
    """Path of a required media tool, or an operational error naming it."""
    found = shutil.which(name)
    if found is None:
        raise RuntimeError(f"{name} is required on PATH to convert and verify video")
    return found


def probe(path: Path) -> dict[str, Any]:
    """Stream facts from ``ffprobe`` with frames counted by decoding: width, height, codec, frames, fps."""
    result = subprocess.run(
        [
            tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,codec_name,nb_read_frames,r_frame_rate,pix_fmt",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    streams = json.loads(result.stdout or "{}").get("streams") or []
    if result.returncode != 0 or not streams:
        return {"ok": False, "error": (result.stderr or "no video stream").strip()[:300]}
    s = streams[0]
    num, _, den = str(s.get("r_frame_rate", "0/1")).partition("/")
    return {
        "ok": True,
        "width": int(s["width"]),
        "height": int(s["height"]),
        "codec": s.get("codec_name"),
        "frames": int(s.get("nb_read_frames") or 0),
        "fps": float(num) / float(den or 1) if float(den or 1) else 0.0,
        "pix_fmt": s.get("pix_fmt"),
    }


def size_and_count(path: Path) -> tuple[int, int, int]:
    """``(width, height, frames)`` from the container header without decoding; frames may be 0 if unknown."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        return (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


class Selection:
    """Sequentially decode the frames at ``indices`` (strictly increasing) of a native MP4 as BGR images."""

    def __init__(self, path: Path, indices: Sequence[int]) -> None:
        import cv2

        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open {path}")
        self._indices = list(map(int, indices))
        self._next = 0  # frame ordinal the next grab returns
        self._at = 0  # position in the indices

    def take(self, count: int) -> Iterator[np.ndarray]:
        """The next ``count`` selected frames."""
        for _ in range(count):
            target = self._indices[self._at]
            while self._next < target:
                if not self._cap.grab():
                    raise RuntimeError(f"video ended before frame {target}")
                self._next += 1
            ok, frame = self._cap.read()
            if not ok:
                raise RuntimeError(f"video ended before frame {target}")
            self._next += 1
            self._at += 1
            yield frame

    def close(self) -> None:
        self._cap.release()


class Encoder:
    """One libx264 encode of delivered images, with a bounded keyframe interval, through an ffmpeg pipe."""

    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        self.path, self.width, self.height = path, width, height
        self._proc = subprocess.Popen(
            [
                tool("ffmpeg"),
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                str(CRF),
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-g",
                str(GOP_FRAMES),
                str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.frames = 0

    def write(self, image: np.ndarray) -> None:
        if image.shape[:2] != (self.height, self.width):
            raise ValueError(f"image {image.shape[:2]} does not match the view size {(self.height, self.width)}")
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(image, dtype=np.uint8).tobytes())
        self.frames += 1

    def release(self) -> bool:
        """Finish the file; True only if ffmpeg exited cleanly."""
        if self._proc.stdin is not None and not self._proc.stdin.closed:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        code = self._proc.wait()
        if self._proc.stderr is not None:
            self._proc.stderr.close()
        return code == 0

    def abandon(self) -> bool:
        if self._proc.poll() is None:
            self._proc.kill()
        self.release()
        return True
