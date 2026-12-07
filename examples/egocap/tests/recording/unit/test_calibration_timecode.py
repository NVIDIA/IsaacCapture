# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# The time code rendered and read back through what a camera does to it. No screen and no camera is used.

import cv2
import numpy as np
import pytest
from timecode_scenes import scene

from egocap.calibration import timecode
from egocap.calibration.timecode import (
    AMBIGUOUS,
    CHECKSUM,
    COLUMNS,
    COPY_ROWS,
    LOW_CONTRAST,
    NOT_FOUND,
    ROWS,
    TOO_SMALL,
    TORN,
    cells,
    read,
    refresh_code,
    render,
    tick_of,
)

TICK, NEXT_TICK = 9_876_543, 9_876_560
REFRESH = refresh_code(1 / 60)


def test_a_time_is_stated_in_whole_milliseconds_counted_round():
    assert tick_of(12.3456) == 12_345
    assert tick_of(timecode.WRAP_S + 0.0025) == 2
    assert timecode.WRAP_S == pytest.approx(16_777.216)


@pytest.mark.parametrize(
    ("period_s", "stated"),
    [(1 / 60, 67), (1 / 144, 28), (0.06375, 255), (0.064, 0), (0.0001, 0), (0.0, 0), (float("nan"), 0)],
)
def test_a_refresh_period_is_stated_in_quarter_milliseconds_and_one_that_cannot_be_is_zero(period_s, stated):
    assert refresh_code(period_s) == stated


def test_the_grid_states_the_time_twice_the_second_time_inverted_between_two_fixed_rows():
    grid = cells(TICK, REFRESH)
    assert grid.shape == (ROWS, COLUMNS)
    assert grid[0].tolist() == [bool(cell) for cell in timecode.HEAD_ROW]
    assert grid[-1].tolist() == [bool(cell) for cell in timecode.FOOT_ROW]
    upper, lower = grid[1 : 1 + COPY_ROWS], grid[1 + COPY_ROWS : -1]
    assert np.array_equal(upper, ~lower)
    bits = "".join(str(int(cell)) for cell in upper.flatten())
    assert int(bits[:24], 2) == TICK and int(bits[24:32], 2) == REFRESH


def test_the_fixed_rows_tell_the_code_from_itself_upside_down():
    assert sum(a != b for a, b in zip(timecode.HEAD_ROW, reversed(timecode.FOOT_ROW))) >= 4
    assert sum(timecode.HEAD_ROW) == sum(timecode.FOOT_ROW) == COLUMNS // 2


def test_the_layout_handed_to_the_page_is_the_readers_own():
    stated = timecode.layout()
    assert stated["columns"] == COLUMNS and stated["copy_rows"] == COPY_ROWS
    assert stated["head_row"] == list(timecode.HEAD_ROW) and stated["foot_row"] == list(timecode.FOOT_ROW)
    assert stated["tick_ms"] == 1.0 and stated["refresh_unit_ms"] == 0.25
    assert (stated["time_bits"] + stated["refresh_bits"] + stated["crc_bits"]) == COLUMNS * COPY_ROWS


def test_the_code_as_rendered_is_read_back_with_its_place_in_the_picture():
    found = read(render(TICK, REFRESH))
    assert (found.reason, found.tick, found.seen) == (None, TICK, True)
    assert found.refresh_s == pytest.approx(REFRESH * 0.00025)
    assert found.row == pytest.approx(0.5, abs=0.02) and found.cell_px == pytest.approx(16.0, abs=0.5)


@pytest.mark.parametrize(
    "view",
    [
        {},
        {"scale": 0.3},
        {"angle": 15.0, "tilt": 0.2},
        {"angle": 90.0},
        {"angle": 180.0},
        {"angle": 270.0, "blur": 1.0, "noise": 6.0},
        {"tilt": 0.35, "blur": 0.8, "noise": 4.0},
        {"background": 15},
        {"background": 245},
        {"shift": (60.0, -40.0), "scale": 0.3},
    ],
)
def test_the_code_is_read_scaled_turned_tilted_blurred_and_noisy(view):
    found = read(scene(render(TICK, REFRESH), **view))
    assert (found.reason, found.tick) == (None, TICK)


def test_a_colour_picture_is_read_as_a_grey_one_is():
    picture = cv2.cvtColor(scene(render(TICK, REFRESH)), cv2.COLOR_GRAY2BGR)
    assert read(picture).tick == TICK


def test_where_the_code_lies_down_the_picture_is_reported():
    assert read(scene(render(TICK, REFRESH), scale=0.25, shift=(0.0, -70.0))).row < 0.3
    assert read(scene(render(TICK, REFRESH), scale=0.25, shift=(0.0, 70.0))).row > 0.7


@pytest.mark.parametrize("share", [0.3, 0.5, 0.7])
def test_a_picture_exposed_across_a_change_of_the_display_is_refused_not_read_as_either_time(share):
    blend = (1 - share) * render(TICK, REFRESH).astype(float) + share * render(NEXT_TICK, REFRESH)
    found = read(scene(blend))
    assert (found.reason, found.seen) == (AMBIGUOUS, True)


@pytest.mark.parametrize("share", [0.06, 0.2, 0.8, 0.94])
def test_a_camera_with_a_tone_curve_shows_a_change_from_a_twentieth_of_the_exposure_on(share):
    linear = (1 - share) * render(TICK, REFRESH).astype(float) + share * render(NEXT_TICK, REFRESH)
    assert read(scene(255.0 * (linear / 255.0) ** (1 / 2.2))).reason == AMBIGUOUS


@pytest.mark.parametrize(("share", "read_as"), [(0.1, TICK), (0.9, NEXT_TICK)])
def test_a_picture_with_a_tenth_of_another_time_is_read_as_the_time_it_mostly_shows(share, read_as):
    blend = (1 - share) * render(TICK, REFRESH).astype(float) + share * render(NEXT_TICK, REFRESH)
    assert read(scene(blend)).tick == read_as


def test_a_picture_split_between_two_times_along_a_row_is_refused():
    upper, lower = render(TICK, REFRESH), render(NEXT_TICK, REFRESH)
    refused = set()
    # The split is put below each row of cells from the first the two times differ in.
    for row in range(7, 14):
        torn = upper.copy()
        torn[row * 16 + 5 :] = lower[row * 16 + 5 :]
        found = read(scene(torn))
        assert found.reason in (TORN, AMBIGUOUS, CHECKSUM) and found.seen
        refused.add(found.reason)
    assert TORN in refused


def test_a_split_that_leaves_one_time_in_every_cell_that_differs_reads_that_time():
    upper, lower = render(TICK, REFRESH), render(NEXT_TICK, REFRESH)
    high, low = upper.copy(), upper.copy()
    # Above the first row the two times differ in, and in the last fixed row.
    high[4 * 16 + 5 :] = lower[4 * 16 + 5 :]
    low[14 * 16 + 5 :] = lower[14 * 16 + 5 :]
    assert read(scene(high)).tick == NEXT_TICK and read(scene(low)).tick == TICK


def test_two_copies_changed_alike_fail_the_checksum():
    picture = render(TICK, REFRESH)
    border = 3 * 16
    # One cell of the statement and its inverse, swapped: the copies still agree, on a time never shown.
    for row in (1, 1 + COPY_ROWS):
        cell = picture[border + row * 16 : border + (row + 1) * 16, border + 7 * 16 : border + 8 * 16]
        cell[:] = 255 - cell
    assert read(picture).reason == CHECKSUM


def test_a_code_that_states_no_refresh_period_is_refused():
    assert read(render(TICK, 0)).reason == CHECKSUM


def test_a_code_too_small_in_the_picture_is_said_to_be_too_small():
    found = read(scene(render(TICK, REFRESH), scale=0.14, size=(480, 640)))
    assert found.reason == TOO_SMALL and found.cell_px < timecode.MIN_CELL_PX and not found.seen


def test_a_faint_code_is_said_to_be_faint_and_a_clear_one_beside_it_is_still_read():
    faint = 120 + render(TICK, REFRESH).astype(float) * 30 / 255
    alone = scene(faint, background=135)
    assert read(alone).reason == LOW_CONTRAST
    both = np.hstack([scene(faint, background=135), scene(render(NEXT_TICK, REFRESH), background=135, scale=0.3)])
    assert read(both).tick == NEXT_TICK


@pytest.mark.parametrize(
    "picture",
    [
        np.full((240, 320), 128, dtype=np.uint8),
        np.random.default_rng(1).integers(0, 255, (240, 320)).astype(np.uint8),
        # A dark four-sided thing that is no code, and one with nothing in it at all.
        scene(np.pad(np.zeros((200, 150), dtype=np.uint8), 40, constant_values=255)),
        scene(np.pad(np.full((200, 150), 100, dtype=np.uint8), 40, constant_values=255), background=101),
    ],
)
def test_a_picture_without_the_code_gives_no_reading(picture):
    found = read(picture)
    assert found.reason == NOT_FOUND and not found.seen


def test_a_mirrored_code_is_not_read_as_a_time():
    assert read(scene(render(TICK, REFRESH)[:, ::-1])).reason == NOT_FOUND
