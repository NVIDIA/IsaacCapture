# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A display that shows the time code and cameras that film it, simulated: no screen and no camera is used.

The display draws one code per refresh, for the time the refresh was drawn at, and shows it one display lag
later for one refresh period. A camera gathers light over its exposure, so a picture is the codes on screen
during it, each weighted by its share of the exposure, and is stamped one camera latency after the middle of
the exposure.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import zarr

from egocap.calibration import timecode
from egocap.calibration.timecode import Reading

#: The share of an exposure another code may have before a linear camera's picture reads as in between.
CLEAN_SHARE = 0.75


def scene(
    code: np.ndarray,
    *,
    size=(240, 320),
    scale=0.45,
    angle=0.0,
    tilt=0.0,
    blur=0.0,
    noise=0.0,
    background=110,
    shift=(0.0, 0.0),
    seed=0,
) -> np.ndarray:
    """A grey camera picture of ``code`` on a screen in a room: scaled, turned by ``angle`` degrees, seen from
    the side by ``tilt`` (a share of its width the far edge shrinks by), blurred, with sensor noise."""
    height, width = code.shape
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    turn = math.radians(angle)
    centred = (corners - [width / 2, height / 2]) * scale
    placed = np.stack(
        [
            centred[:, 0] * math.cos(turn) - centred[:, 1] * math.sin(turn) + size[1] / 2 + shift[0],
            centred[:, 0] * math.sin(turn) + centred[:, 1] * math.cos(turn) + size[0] / 2 + shift[1],
        ],
        axis=1,
    ).astype(np.float32)
    # The far edge of a screen seen from the side is shorter than the near one.
    placed[1] += (placed[2] - placed[1]) * tilt / 2
    placed[2] -= (placed[2] - placed[1]) * tilt / 2
    picture = np.full(size, background, dtype=np.uint8)
    cv2.warpPerspective(
        np.clip(code, 0, 255).astype(np.uint8),
        cv2.getPerspectiveTransform(corners, placed),
        (size[1], size[0]),
        dst=picture,
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_TRANSPARENT,
    )
    if blur:
        picture = cv2.GaussianBlur(picture, (0, 0), blur)
    if noise:
        noisy = picture.astype(np.float64) + np.random.default_rng(seed).normal(0.0, noise, picture.shape)
        picture = np.clip(noisy, 0, 255).astype(np.uint8)
    return picture


def on_screen(start_s: float, end_s: float, refresh_s: float, display_lag_s: float) -> list[tuple[int, float]]:
    """The codes on screen between two moments, each as the time it states (in steps) and its share of the
    span."""
    first = math.floor((start_s - display_lag_s) / refresh_s)
    last = math.floor((end_s - display_lag_s) / refresh_s)
    shown = []
    for refresh in range(first, last + 1):
        drawn = refresh * refresh_s
        visible = (drawn + display_lag_s, drawn + display_lag_s + refresh_s)
        share = (min(end_s, visible[1]) - max(start_s, visible[0])) / (end_s - start_s)
        if share > 0:
            shown.append((timecode.tick_of(drawn), share))
    return shown


def filmed(exposed_s: float, exposure_s: float, refresh_s: float, display_lag_s: float) -> np.ndarray:
    """What the display showed over an exposure about ``exposed_s``, as a linear camera gathers it."""
    refresh = timecode.refresh_code(refresh_s)
    shown = on_screen(exposed_s - exposure_s / 2, exposed_s + exposure_s / 2, refresh_s, display_lag_s)
    return sum(share * timecode.render(tick, refresh, 8).astype(np.float64) for tick, share in shown)


def reading(exposed_s: float, exposure_s: float, refresh_s: float, display_lag_s: float, row=0.5) -> Reading:
    """What the reader makes of that picture, without drawing it: one code when it has enough of the
    exposure, in between otherwise."""
    shown = on_screen(exposed_s - exposure_s / 2, exposed_s + exposure_s / 2, refresh_s, display_lag_s)
    tick, share = max(shown, key=lambda item: item[1])
    if share < CLEAN_SHARE:
        return Reading(timecode.AMBIGUOUS, row=row, cell_px=8.0)
    return Reading(None, tick, timecode.refresh_code(refresh_s) * timecode.REFRESH_UNIT_S, row, 8.0)


def write_take(path: Path, cameras: dict[str, dict], *, refresh_s: float, display_lag_s: float) -> Path:
    """Write an episode in the recorder's layout whose cameras filmed the display.

    Each camera states ``latency_s``, ``fps``, ``exposure_s``, ``frames`` and ``start_s``, and may state how
    the code lies in its picture (``scene``'s arguments, under ``view``).
    """
    path = Path(path)
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    for name, camera in cameras.items():
        exposed = camera["start_s"] + np.arange(camera["frames"]) / camera["fps"]
        stamped = exposed + camera["latency_s"]
        group = root.create_group(name)
        group.create_array("capture_time", data=stamped)
        group.create_array("receive_time", data=stamped)
        writer = cv2.VideoWriter(
            str(path / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), camera["fps"], (320, 240)
        )
        for index, moment in enumerate(exposed):
            code = filmed(moment, camera["exposure_s"], refresh_s, display_lag_s)
            picture = scene(code, noise=2.0, seed=index, **camera.get("view", {}))
            writer.write(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR))
        writer.release()
    return path
