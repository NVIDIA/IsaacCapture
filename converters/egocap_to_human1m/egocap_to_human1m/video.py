# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Media tools: probe an MP4, decode selected frames from a native take and encode a delivered video once."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

#: Keyframe interval in frames; the shard writer refuses spacing above 16.
GOP_FRAMES = 15
CRF = 12
#: Ticks per second of a timed video's presentation times.
TIMESCALE = 90000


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
    times = subprocess.run(
        [
            tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,duration_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if times.returncode != 0:
        return {"ok": False, "error": (times.stderr or "packet times unreadable").strip()[:300]}
    packets = []
    for line in times.stdout.split():
        pts_text, _, duration_text = line.partition(",")
        if pts_text not in ("", "N/A"):
            packets.append((float(pts_text), float(duration_text) if duration_text not in ("", "N/A") else None))
    packets.sort()
    pts = [t for t, _ in packets]
    durations = [d for _, d in packets]
    num, _, den = str(s.get("r_frame_rate", "0/1")).partition("/")
    return {
        "ok": True,
        "width": int(s["width"]),
        "height": int(s["height"]),
        "codec": s.get("codec_name"),
        "frames": int(s.get("nb_read_frames") or 0),
        "fps": float(num) / float(den or 1) if float(den or 1) else 0.0,
        "pix_fmt": s.get("pix_fmt"),
        "pts": pts,  # presentation times in seconds, in presentation order
        "durations": durations,  # each packet's duration in seconds, None where the container states none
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


def require_timed() -> None:
    """Fail now, before anything is staged, unless PyAV and its libx264 encoder are present."""
    try:
        import av
    except ImportError as error:
        raise RuntimeError("omit mode writes per-frame presentation times and needs PyAV (pip install av)") from error
    if "libx264" not in av.codecs_available:
        raise RuntimeError("this PyAV build has no libx264 encoder")


class Encoder:
    """One libx264 encode of delivered images at a constant rate, with a bounded keyframe interval, through ffmpeg."""

    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        self.path, self.width, self.height = path, width, height
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 - a file, so a chatty ffmpeg can never fill a pipe and block
        self.error = ""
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
            stderr=self._log,
        )
        self.frames = 0

    def write(self, image: np.ndarray) -> None:
        if image.shape[:2] != (self.height, self.width):
            raise ValueError(f"image {image.shape[:2]} does not match the view size {(self.height, self.width)}")
        assert self._proc.stdin is not None
        self._proc.stdin.write(memoryview(np.ascontiguousarray(image, dtype=np.uint8)).cast("B"))
        self.frames += 1

    def release(self) -> bool:
        """Finish the file; True only if ffmpeg exited cleanly."""
        if self._proc.stdin is not None and not self._proc.stdin.closed:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg already exited; its exit code and log say why
        code = self._proc.wait()
        if not self._log.closed:
            self._log.seek(max(0, self._log.seek(0, 2) - 4096))
            self.error = self._log.read().decode(errors="replace").strip()[-300:]
            self._log.close()
        return code == 0

    def abandon(self) -> bool:
        if self._proc.poll() is None:
            self._proc.kill()
        self.release()
        return True


def timed_ticks(times: Sequence[float]) -> np.ndarray:
    """``times`` rounded once to ``TIMESCALE`` ticks, checked finite and strictly increasing."""
    scaled = np.asarray(times, dtype=np.float64) * TIMESCALE
    if not np.isfinite(scaled).all():
        raise ValueError("presentation times must be finite")
    ticks = np.rint(scaled).astype(np.int64)
    if (np.diff(ticks) < 1).any():
        raise ValueError("presentation times are not increasing at 1/90000 s")
    return ticks


class TimedEncoder:
    """The same encode with each image presented at its own measured time (PyAV), so gaps stay in the file.

    ``times`` are seconds from the first image; they are rounded once to ``TIMESCALE`` ticks and must stay strictly
    increasing after that."""

    def __init__(
        self, path: Path, width: int, height: int, fps: int, times: Sequence[float], ticks: np.ndarray | None = None
    ) -> None:
        require_timed()
        import av

        self._ticks = timed_ticks(times) if ticks is None else ticks
        self.path, self.width, self.height, self.error, self.frames = path, width, height, "", 0
        self._av = av
        self._out = av.open(str(path), mode="w", format="mp4", options={"video_track_timescale": str(TIMESCALE)})
        self._stream = self._out.add_stream("libx264", rate=fps)
        codec = self._stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.time_base = self._stream.time_base = Fraction(1, TIMESCALE)
        codec.max_b_frames, codec.gop_size = 0, GOP_FRAMES
        codec.options = {"crf": str(CRF), "preset": "medium"}

    def write(self, image: np.ndarray) -> None:
        if image.shape[:2] != (self.height, self.width):
            raise ValueError(f"image {image.shape[:2]} does not match the view size {(self.height, self.width)}")
        frame = self._av.VideoFrame.from_ndarray(np.ascontiguousarray(image, dtype=np.uint8), format="bgr24")
        frame.pts, frame.time_base = int(self._ticks[self.frames]), Fraction(1, TIMESCALE)
        for packet in self._stream.encode(frame):
            self._out.mux(packet)
        self.frames += 1

    def release(self) -> bool:
        """Flush and close the file; True unless the encoder failed."""
        try:
            for packet in self._stream.encode(None):
                self._out.mux(packet)
        except Exception as error:  # noqa: BLE001 - any encoder failure refuses the take with its message
            self.error = str(error)[-300:]
            return False
        finally:
            self._out.close()
        return self.frames == len(self._ticks)

    def abandon(self) -> bool:
        try:
            self._out.close()
        except Exception:  # noqa: BLE001, S110 - the file is discarded anyway
            pass
        return True
