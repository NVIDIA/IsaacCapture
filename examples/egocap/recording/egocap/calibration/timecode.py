# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The time code a display shows and a camera reads back: its layout, a renderer and the reader.

The code is a grid of black and white cells inside a black frame on a white margin. It states a time in whole
milliseconds and the display's refresh period, with a checksum, and states them twice: once as they are and once
with every cell inverted. A reader finds the frame as a dark quadrilateral, straightens it, and takes each
cell's brightness between the black and the white of cells whose colour is fixed.

A display shows one picture per refresh, and a camera's exposure can span the change from one to the next, in
time (the exposure is still open when the display changes) or in space (a rolling shutter, or the display's own
top-to-bottom update, puts one code in the upper rows and the next in the lower). Such a picture shows no one
time, and is refused here rather than read as either:

- a cell that changed during the exposure is neither black nor white, and a cell between the two is refused.
  The inverted copy makes that even-handed: every change darkens one cell and lightens another, so whichever
  way a camera's tone curve bends, one of the pair lands in between;
- the two copies stand one above the other, so a picture split along a row reads two different times, or a
  copy that fails its checksum.

The page that shows the code draws it from the layout this module states (``layout``), so there is one
statement of where each bit lies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

__all__ = [
    "AMBIGUOUS",
    "CHECKSUM",
    "LOW_CONTRAST",
    "NOT_FOUND",
    "REFRESH_UNIT_S",
    "TICK_S",
    "TOO_SMALL",
    "TORN",
    "WRAP_S",
    "Reading",
    "cells",
    "layout",
    "read",
    "refresh_code",
    "render",
    "tick_of",
]

#: What one step of the stated time is. A millisecond is finer than any display's refresh period, and a time
#: floored to it is on average half of it early, which whoever uses a reading adds back.
TICK_S = 0.001
#: The bits the time is stated in. With millisecond steps the count starts over every 4.66 hours; a frame's own
#: time says which round a reading belongs to, as long as the two are less than half of that apart.
TIME_BITS = 24
WRAP_S = (1 << TIME_BITS) * TICK_S
#: The step and the bits the display's refresh period is stated in: quarter milliseconds up to 63.75 ms, which
#: tells 144 Hz (6.94 ms) from 120 Hz (8.33 ms) and reaches down to a 16 Hz display. Zero states no period and
#: is never shown.
REFRESH_UNIT_S = 0.00025
REFRESH_BITS = 8
#: The checksum over the four bytes stated: a CRC-8 (polynomial x^8 + x^2 + x + 1). It starts from all ones so
#: that a copy of all-black cells is not a valid statement of time zero.
_CRC_BITS = 8
_CRC_POLY = 0x07
_CRC_START = 0xFF

#: The grid inside the frame, in cells: a fixed row, one copy of the statement, its inverse, a fixed row.
COLUMNS = 8
COPY_ROWS = (TIME_BITS + REFRESH_BITS + _CRC_BITS) // COLUMNS
ROWS = 2 * COPY_ROWS + 2
#: The fixed rows, white cells as ones. They say which way up the code is: read upside down, the last row
#: reversed stands where the first should, and the two differ in five cells. Each has four cells of either
#: colour, which are the white and the black a picture's other cells are measured between.
HEAD_ROW = (1, 0, 1, 1, 0, 0, 1, 0)
FOOT_ROW = (0, 1, 1, 1, 0, 1, 0, 0)
#: The black frame round the grid, and the white margin a display leaves round the frame, in cells. The margin
#: is what separates the frame from a dark screen edge or a dark room.
FRAME_CELLS = 1
MARGIN_CELLS = 2

#: Why a picture gives no reading. The first three say the code was not seen well enough to try; the last
#: three say it was seen, and showed more than one time.
NOT_FOUND = "not_found"
TOO_SMALL = "too_small"
LOW_CONTRAST = "low_contrast"
AMBIGUOUS = "ambiguous"
TORN = "torn"
CHECKSUM = "checksum"

#: The side of a cell in the straightened picture the cells are sampled from, in pixels, and the share of a
#: cell's side that is sampled, about its middle: the outer quarter on each side is where a neighbour's light
#: spills in and where a corner found a pixel off shifts the grid.
_CELL_PX = 16
_SAMPLED_SHARE = 0.5
#: The smallest cell read, in pixels of the camera's picture. Lens blur and video compression smear an edge
#: over a pixel or two, so the sampled middle half of a cell needs two clean pixels: four for the cell.
MIN_CELL_PX = 4.0
#: The least difference between white and black, in grey levels of 255, for a picture to be read. Sensor noise
#: and compression move a cell's mean by a few levels; the in-between band starts a quarter of the contrast
#: from either end, and at 40 levels that quarter is 10 levels, clear of the noise.
MIN_CONTRAST = 40.0
#: A cell darker than the lower share of the way from black to white is black, one lighter than the upper share
#: white, and one between them changed during the exposure. A quarter leaves room for uneven lighting across
#: the code and still catches an exposure that had as little as a quarter of its light from the other picture
#: (on a camera with a tone curve, far less: a twentieth of white reads as a quarter of the way up).
_BLACK_BELOW = 0.25
_WHITE_ABOVE = 0.75
#: How many of the largest dark quadrilaterals of a picture are tried as the frame. A screen in a room shows a
#: handful of dark four-sided things (its own edge, a window, a keyboard); the frame is among the largest.
_MAX_CANDIDATES = 12
#: How close to its outline a traced shape must come to count as four-sided, as a share of its perimeter.
_QUAD_TOLERANCE = 0.03


@dataclass(frozen=True)
class Reading:
    """What one picture says of the time code: a time and a refresh period, or why it gives none."""

    #: Why the picture gives no reading (one of this module's reasons); None for a picture that was read.
    reason: str | None = None
    #: The time stated, in steps of ``TICK_S`` counted round ``WRAP_S``.
    tick: int = 0
    #: The display's refresh period as the code states it, in seconds.
    refresh_s: float = 0.0
    #: How far down the picture the middle of the code lay, as a share of the picture's height. A camera whose
    #: rows are exposed one after another saw the code when those rows were.
    row: float = 0.0
    #: The side of one cell in the picture, in pixels.
    cell_px: float = 0.0

    @property
    def seen(self) -> bool:
        """Whether the code itself was made out in the picture, read or not: a picture that shows it and gives
        no single time is one the display changed under."""
        return self.reason in (None, AMBIGUOUS, TORN, CHECKSUM)


def tick_of(seconds: float) -> int:
    """The time ``seconds`` as the code states it: whole steps, counted round."""
    return int(seconds // TICK_S) % (1 << TIME_BITS)


def refresh_code(refresh_s: float) -> int:
    """A refresh period as the code states it, in whole steps; zero for one it cannot state."""
    steps = round(refresh_s / REFRESH_UNIT_S) if np.isfinite(refresh_s) else 0
    return steps if 0 < steps < (1 << REFRESH_BITS) else 0


def _crc(payload: int) -> int:
    """The checksum of the four bytes of ``payload``, most significant bit first."""
    crc = _CRC_START
    for shift in (24, 16, 8, 0):
        crc ^= (payload >> shift) & 0xFF
        for _ in range(8):
            crc = ((crc << 1) ^ _CRC_POLY) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def _statement(tick: int, refresh: int) -> list[int]:
    """The bits one copy states, in the order its cells are laid out: the time, the refresh period and the
    checksum of the two, each most significant bit first."""
    payload = ((tick % (1 << TIME_BITS)) << REFRESH_BITS) | (refresh % (1 << REFRESH_BITS))
    word = (payload << _CRC_BITS) | _crc(payload)
    bits = TIME_BITS + REFRESH_BITS + _CRC_BITS
    return [(word >> (bits - 1 - place)) & 1 for place in range(bits)]


def cells(tick: int, refresh: int) -> np.ndarray:
    """The grid inside the frame for a time and a refresh period, as stated: ``ROWS`` by ``COLUMNS``, true
    where a cell is white."""
    copy = np.array(_statement(tick, refresh), dtype=bool).reshape(COPY_ROWS, COLUMNS)
    head, foot = np.array(HEAD_ROW, dtype=bool), np.array(FOOT_ROW, dtype=bool)
    return np.vstack([head[None, :], copy, ~copy, foot[None, :]])


def layout() -> dict[str, Any]:
    """Everything a program that draws the code needs, as plain values: the page is given this, so that it and
    the reader hold one statement of the layout."""
    return {
        "tick_ms": TICK_S * 1000.0,
        "time_bits": TIME_BITS,
        "refresh_unit_ms": REFRESH_UNIT_S * 1000.0,
        "refresh_bits": REFRESH_BITS,
        "crc_bits": _CRC_BITS,
        "crc_poly": _CRC_POLY,
        "crc_start": _CRC_START,
        "columns": COLUMNS,
        "copy_rows": COPY_ROWS,
        "head_row": list(HEAD_ROW),
        "foot_row": list(FOOT_ROW),
        "frame_cells": FRAME_CELLS,
        "margin_cells": MARGIN_CELLS,
    }


def render(tick: int, refresh: int, cell_px: int = _CELL_PX) -> np.ndarray:
    """The code as a display shows it, as a grey picture: the grid in its black frame on its white margin,
    each cell ``cell_px`` pixels a side."""
    grid = cells(tick, refresh)
    border = FRAME_CELLS + MARGIN_CELLS
    picture = np.full((ROWS + 2 * border, COLUMNS + 2 * border), 255, dtype=np.uint8)
    # The frame is drawn whole and the grid over its inside, so a frame of any thickness stays closed.
    picture[MARGIN_CELLS:-MARGIN_CELLS, MARGIN_CELLS:-MARGIN_CELLS] = 0
    picture[border:-border, border:-border] = np.where(grid, 255, 0)
    return np.kron(picture, np.ones((cell_px, cell_px), dtype=np.uint8))


def _grey(picture: np.ndarray) -> np.ndarray:
    """A camera's picture as one grey plane, whatever it came as."""
    if picture.ndim == 2:
        return picture
    return cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)


def _candidates(grey: np.ndarray) -> list[np.ndarray]:
    """The dark four-sided shapes of a picture that could be the frame, largest first, each as its four
    corners in the order they are met going clockwise on the screen."""
    smooth = cv2.GaussianBlur(grey, (3, 3), 0)
    found: dict[tuple[int, ...], tuple[float, np.ndarray]] = {}
    # One threshold for the whole picture finds the frame on an evenly lit screen; a threshold that follows the
    # brightness near each pixel finds it when a window or a lamp shares the picture.
    block = max(15, (min(grey.shape) // 8) | 1)
    binaries = (
        cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 5),
    )
    for binary in binaries:
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            quad = cv2.approxPolyDP(contour, _QUAD_TOLERANCE * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            corners = quad.reshape(4, 2).astype(np.float32)
            # The shoelace sum is positive for corners that go clockwise where y grows downwards.
            after = np.roll(corners, -1, axis=0)
            turn = float((corners[:, 0] * after[:, 1] - corners[:, 1] * after[:, 0]).sum())
            if turn < 0:
                corners = corners[::-1].copy()
            # Both thresholds find the same frame; it is tried once.
            found.setdefault(tuple(int(v) // 4 for v in corners.flatten()), (abs(turn) / 2.0, corners))
    ranked = sorted(found.values(), key=lambda item: item[0], reverse=True)
    return [corners for _, corners in ranked[:_MAX_CANDIDATES]]


def _cell_means(grey: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The mean brightness of the middle of every cell of the frame and the grid inside it, with ``corners``
    taken as the frame's own, the first of them its top left."""
    wide, high = COLUMNS + 2 * FRAME_CELLS, ROWS + 2 * FRAME_CELLS
    target = np.array([[0, 0], [wide, 0], [wide, high], [0, high]], dtype=np.float32) * _CELL_PX
    straight = cv2.warpPerspective(
        grey, cv2.getPerspectiveTransform(corners, target), (wide * _CELL_PX, high * _CELL_PX)
    )
    skip = int(_CELL_PX * (1.0 - _SAMPLED_SHARE) / 2.0)
    middles = straight.reshape(high, _CELL_PX, wide, _CELL_PX)[:, skip:-skip, :, skip:-skip]
    return middles.astype(np.float64).mean(axis=(1, 3))


def _levels(means: np.ndarray) -> np.ndarray | float | None:
    """Every cell of the grid as a share of the way from black to white, by the fixed rows of this view.

    None when the fixed rows are not there, which is what a wrong shape or a wrong way up looks like. The
    contrast alone, as a number, when they are there and black and white lie too close to read the rest.
    """
    inner = means[FRAME_CELLS:-FRAME_CELLS, FRAME_CELLS:-FRAME_CELLS]
    fixed = np.concatenate([inner[0], inner[-1]])
    white_cells = np.array(HEAD_ROW + FOOT_ROW, dtype=bool)
    # The frame is black all round, and counts with the fixed rows' black cells.
    frame = np.concatenate([means[0], means[-1], means[1:-1, 0], means[1:-1, -1]])
    black = float(np.median(np.concatenate([fixed[~white_cells], frame])))
    white = float(np.median(fixed[white_cells]))
    contrast = white - black
    # Without any contrast there is no scale to place a cell on; such a shape is not the code.
    if contrast <= 1.0:
        return None
    levels = (inner - black) / contrast
    fixed_levels = np.concatenate([levels[0], levels[-1]])
    # Every fixed cell on its own side of the middle, and the frame dark: this is the code, this way up.
    as_stated = np.all((fixed_levels > 0.5) == white_cells) and np.all((frame - black) / contrast < 0.5)
    if not as_stated:
        return None
    return levels if contrast >= MIN_CONTRAST else contrast


def _word(bits: np.ndarray) -> int:
    """The cells of one copy as the number they spell, most significant bit first."""
    word = 0
    for bit in bits.flatten():
        word = (word << 1) | int(bit)
    return word


def _stated(levels: np.ndarray) -> tuple[str | None, int, int]:
    """What the grid's two copies state: why they give no one statement, or the time and the refresh period."""
    data = levels[1:-1]
    # A cell between black and white had light from two pictures of the display.
    if np.any((data > _BLACK_BELOW) & (data < _WHITE_ABOVE)):
        return AMBIGUOUS, 0, 0
    white = data > 0.5
    upper, lower = white[:COPY_ROWS], ~white[COPY_ROWS:]
    # Two clean copies that differ are two pictures of the display, one above the other.
    if not np.array_equal(upper, lower):
        return TORN, 0, 0
    word = _word(upper)
    payload, crc = word >> _CRC_BITS, word & ((1 << _CRC_BITS) - 1)
    refresh = payload & ((1 << REFRESH_BITS) - 1)
    # Both copies changed alike, cell for cell and its inverse: not one display picture either. A period of
    # zero is never shown.
    if crc != _crc(payload) or refresh == 0:
        return CHECKSUM, 0, 0
    return None, payload >> REFRESH_BITS, refresh


def read(picture: np.ndarray) -> Reading:
    """Read the time code in a camera's picture (grey, or colour in OpenCV's order).

    Every dark four-sided shape is tried each way up until one shows the fixed rows. The reading says the
    time and the refresh period, or why the picture gives none.
    """
    grey = _grey(picture)
    height = grey.shape[0]
    cells_across = (COLUMNS + 2 * FRAME_CELLS) * (ROWS + 2 * FRAME_CELLS)
    faint: Reading | None = None
    for corners in _candidates(grey):
        cell_px = float(np.sqrt(cv2.contourArea(corners) / cells_across))
        row = float(corners[:, 1].mean() / height)
        for turn in range(4):
            levels = _levels(_cell_means(grey, np.roll(corners, -turn, axis=0)))
            if levels is None:
                continue
            # The fixed rows are there, so this is the code: what is said of the picture is said of it.
            if cell_px < MIN_CELL_PX:
                return Reading(TOO_SMALL, row=row, cell_px=cell_px)
            if not isinstance(levels, np.ndarray):
                # Kept, not returned: a faint reflection of the screen must not hide the screen itself.
                faint = faint or Reading(LOW_CONTRAST, row=row, cell_px=cell_px)
                continue
            reason, tick, refresh = _stated(levels)
            return Reading(reason, tick, refresh * REFRESH_UNIT_S, row, cell_px)
    return faint or Reading(NOT_FOUND)
