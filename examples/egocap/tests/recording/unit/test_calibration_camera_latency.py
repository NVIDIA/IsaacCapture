# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Cameras whose frames are stamped a known time after they were exposed film a simulated display of the time
# code: what the measurement makes of them, what it refuses, and what an install writes.

import json
import logging
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from timecode_scenes import reading, write_take

from egocap.calibration import camera_latency, provenance, station_store, timecode
from egocap.calibration.camera_latency import (
    MAX_UNCERTAINTY_S,
    MIN_READINGS,
    LatencyRefusal,
    Measurement,
    camera_offsets,
    install,
    measure,
    measure_take,
    session_record,
    unused_roles,
)
from egocap.calibration.files import CAMERA_LATENCY, HEAD_EXTRINSICS, HEAD_INTRINSICS, LEFT_WRIST_INTRINSICS
from egocap.calibration.station_store import StationStoreError
from egocap.calibration.take import CalibrationTake, TakeError
from egocap.calibration.timecode import Reading

NOON = datetime(2026, 3, 4, 12, 0, 0, tzinfo=timezone(timedelta(hours=-8)))
START = 5000.0
LATENCY_S, DISPLAY_LAG_S = 0.035, 0.021
#: A display at 75 Hz and a camera a little off 60 frames a second, as real ones are: out of step, so over a
#: few seconds the exposures fall all over the refresh.
REFRESH_S, FPS, EXPOSURE_S = 1 / 75, 59.3, 0.004


def filmed(
    frames=240, *, latency_s=LATENCY_S, refresh_s=REFRESH_S, fps=FPS, exposure_s=EXPOSURE_S, start_s=START, row=0.5
):
    exposed = start_s + 0.0007 + np.arange(frames) / fps
    readings = [reading(moment, exposure_s, refresh_s, DISPLAY_LAG_S, row) for moment in exposed]
    return exposed + latency_s, readings


def figure(measured_s=0.05) -> Measurement:
    return Measurement(measured_s, 0.001, None, 100, 120, 150, 0.012, REFRESH_S, 0.5)


# --- the measurement ---------------------------------------------------------------------------------------------


def test_the_latency_measured_is_the_cameras_plus_the_displays_to_within_a_millisecond():
    measured = measure(*filmed())
    assert measured.measured_s == pytest.approx(LATENCY_S + DISPLAY_LAG_S, abs=0.001)
    assert measured.uncertainty_s < 0.002 and measured.readings >= MIN_READINGS
    assert measured.refresh_s == pytest.approx(REFRESH_S, abs=0.0002)
    assert measured.spread_s <= REFRESH_S and measured.pictures == 240 and measured.seen == 240
    # With no display lag stated the figure is an upper bound of the camera's own latency.
    assert measured.display_lag_s is None and measured.latency_s == measured.measured_s


def test_a_stated_display_lag_comes_off_the_cameras_latency_and_not_off_what_was_measured():
    times, readings = filmed()
    measured = measure(times, readings, DISPLAY_LAG_S)
    assert measured.latency_s == pytest.approx(LATENCY_S, abs=0.001)
    assert measured.measured_s == measure(times, readings).measured_s


@pytest.mark.parametrize("latency_s", [0.0, 0.004, 0.12])
def test_two_cameras_on_one_display_differ_by_the_difference_of_their_latencies(latency_s):
    head, wrist = measure(*filmed()), measure(*filmed(latency_s=latency_s, fps=29.7))
    assert wrist.measured_s - head.measured_s == pytest.approx(latency_s - LATENCY_S, abs=0.0015)


def test_a_time_code_that_started_over_since_the_clock_began_is_read_in_its_own_round():
    measured = measure(*filmed(start_s=3 * timecode.WRAP_S - 1.0))
    assert measured.measured_s == pytest.approx(LATENCY_S + DISPLAY_LAG_S, abs=0.001)


def test_a_code_filmed_away_from_the_middle_of_the_picture_is_noted():
    assert measure(*filmed()).row_note is None
    low = measure(*filmed(row=0.85))
    assert low.row == pytest.approx(0.85) and "85% of the way down" in low.row_note


def test_a_few_readings_far_from_the_rest_are_left_out():
    times, readings = filmed()
    clean = [index for index, found in enumerate(readings) if found.reason is None]
    times[clean[:5]] += 0.05
    measured = measure(times, readings)
    assert measured.measured_s == pytest.approx(LATENCY_S + DISPLAY_LAG_S, abs=0.001)
    assert measured.readings == len(clean) - 5


# --- what is refused, and what the operator is told to change --------------------------------------------------


def unread(reason, count=300):
    return list(np.arange(count) / FPS), [Reading(reason)] * count


@pytest.mark.parametrize(
    ("reason", "advice"),
    [
        (timecode.NOT_FOUND, "Hold the camera so the whole code and its white margin are in the picture"),
        (timecode.TOO_SMALL, "Move the camera closer"),
        (timecode.LOW_CONTRAST, "Raise the screen's brightness"),
    ],
)
def test_too_few_readings_are_refused_with_what_to_change_for_the_reason_most_pictures_gave(reason, advice):
    with pytest.raises(LatencyRefusal) as refused:
        measure(*unread(reason))
    assert f"read in 0 of 300 pictures ({MIN_READINGS} are needed)" in str(refused.value)
    assert advice in str(refused.value)


def test_a_take_with_no_picture_at_all_is_refused():
    with pytest.raises(LatencyRefusal, match="read in 0 of 0 pictures"):
        measure([], [])


def test_pictures_that_mostly_caught_the_display_changing_are_refused_with_the_exposure_to_shorten():
    # An exposure well over the refresh period: every picture holds two codes or three.
    with pytest.raises(LatencyRefusal) as refused:
        measure(*filmed(exposure_s=1.6 * REFRESH_S))
    assert "The display changed during the exposure in 240 of the 240 pictures" in str(refused.value)
    assert f"only 0 show one time ({MIN_READINGS} are needed)" in str(refused.value)
    assert "Shorten the camera's exposure" in str(refused.value)


@pytest.mark.parametrize("off_by_s", [5.0, -5.0, -0.03])
def test_a_code_that_shows_another_clock_is_refused(off_by_s):
    times, readings = filmed()
    with pytest.raises(LatencyRefusal, match="the code must show the clock this station records with"):
        measure(times + off_by_s - LATENCY_S - DISPLAY_LAG_S, readings)


def test_a_figure_that_leaves_a_cameras_latency_once_the_stray_readings_are_out_is_refused():
    # Nine readings far early pull the middle of all of them under a second; the middle of the ninety-one that
    # agree is over it, and that is the figure. What is installed must be what a reader of the file accepts.
    lags = np.concatenate([np.full(9, 0.9), 0.99525 + 0.010 * np.arange(91) / 90])
    assert np.median(lags) < camera_latency.MAX_CAMERA_LAG_S < np.median(lags[9:])
    ticks = 5_000_000 + 17 * np.arange(len(lags))
    times = ticks * timecode.TICK_S + timecode.TICK_S / 2 + REFRESH_S / 2 + lags
    readings = [Reading(None, int(tick), REFRESH_S, 0.5, 8.0) for tick in ticks]
    with pytest.raises(LatencyRefusal, match="the code must show the clock this station records with"):
        measure(times, readings)
    # A hair earlier the same readings give a figure, the largest there is.
    assert measure(times - 0.0003, readings).measured_s == pytest.approx(0.99995, abs=1e-6)


def test_readings_that_do_not_agree_are_refused():
    times, readings = filmed()
    times[::4] += 0.05
    with pytest.raises(LatencyRefusal, match="The readings do not agree: .* lie more than 10 ms from the rest"):
        measure(times, readings)


def test_too_few_readings_left_once_the_stray_ones_are_out_is_refused():
    times, readings = filmed()
    clean = [index for index, found in enumerate(readings) if found.reason is None][: MIN_READINGS + 2]
    times, readings = times[clean], [readings[index] for index in clean]
    # Four in sixty-two is under the share that is refused outright, and leaves fewer than are needed.
    times[:4] += 0.05
    with pytest.raises(LatencyRefusal, match="The readings do not agree"):
        measure(times, readings)


@pytest.mark.parametrize(("rate_hz", "stated_hz"), [(60, 60), (120, 121)])
def test_a_camera_in_step_with_the_display_is_refused_at_any_refresh_rate_with_the_rate_to_set(rate_hz, stated_hz):
    # At 120 Hz half a refresh period is under the uncertainty that is installed: the coverage is what refuses.
    # The code states the period in quarter milliseconds, so 8.33 ms reads back as 8.25.
    with pytest.raises(LatencyRefusal) as refused:
        measure(*filmed(refresh_s=1 / rate_hz, fps=60.0))
    said = str(refused.value)
    # A code that counts in milliseconds leaves the readings a step apart, which is all they cover.
    covered = re.search(
        r"The pictures caught only (\d+)% of the display's refresh period, and 50% is the least", said
    )
    assert covered is not None and int(covered.group(1)) < 20
    assert "in step with the display" in said and f"{stated_hz} Hz refresh" in said and "144 Hz" in said
    assert "120 Hz or more" not in said


def test_a_few_frames_stamped_late_do_not_pass_for_a_camera_out_of_step():
    times, readings = filmed(refresh_s=1 / 120, fps=60.0)
    # Within what one exposure of one code explains, so they stay among the readings, and wider than half a
    # refresh period end to end.
    times[::12] += 0.006
    with pytest.raises(LatencyRefusal, match="in step with the display"):
        measure(times, readings)


def test_a_long_exposure_that_leaves_a_narrow_clean_part_of_a_slow_refresh_is_refused_with_the_exposure():
    with pytest.raises(LatencyRefusal) as refused:
        measure(*filmed(frames=900, refresh_s=1 / 30, exposure_s=0.040))
    assert "The pictures caught only" in str(refused.value)
    assert "the clean ones all caught the same narrow part of its refresh" in str(refused.value)


def test_enough_of_a_slow_refresh_covered_can_still_leave_the_figure_too_uncertain():
    # Six tenths of a 30 Hz refresh covered leaves a fifth of it, 6.7 ms, unknown either way.
    with pytest.raises(LatencyRefusal) as refused:
        measure(*filmed(frames=600, refresh_s=1 / 30, exposure_s=0.8 / 30))
    said = str(refused.value)
    assert "The latency is uncertain by about" in said and f"{MAX_UNCERTAINTY_S * 1000:.0f} ms is the most" in said
    assert "at the display's 30 Hz" in said and "higher refresh rate" in said


def test_the_rule_a_file_is_installed_under_names_every_limit():
    rule = camera_latency.INSTALL_RULE
    assert f"at least {MIN_READINGS} frames" in rule and "at least 50% of the display's refresh period" in rule
    assert "stated uncertainty is at most 5 ms" in rule and "within" not in rule


# --- from a take -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def take(tmp_path_factory):
    cameras = {
        "head": {
            "latency_s": LATENCY_S,
            "fps": FPS,
            "exposure_s": EXPOSURE_S,
            "frames": 150,
            "start_s": START,
            "view": {"scale": 0.9},
        },
        "wrist": {
            "latency_s": LATENCY_S + 0.012,
            "fps": FPS,
            "exposure_s": EXPOSURE_S,
            "frames": 150,
            "start_s": START + 0.003,
            "view": {"scale": 0.9, "angle": 12.0, "tilt": 0.2, "blur": 0.7},
        },
        "away": {
            "latency_s": LATENCY_S,
            "fps": FPS,
            "exposure_s": EXPOSURE_S,
            "frames": 70,
            "start_s": START,
        },
    }
    path = write_take(
        tmp_path_factory.mktemp("session") / "episode_0", cameras, refresh_s=REFRESH_S, display_lag_s=DISPLAY_LAG_S
    )
    return CalibrationTake(path)


def test_cameras_that_filmed_the_display_in_a_take_are_measured_through_its_video(take):
    steps = []
    head = measure_take(take, "head", progress=lambda done, total: steps.append((done, total)))
    wrist = measure_take(take, "wrist", display_lag_s=DISPLAY_LAG_S)
    assert head.measured_s == pytest.approx(LATENCY_S + DISPLAY_LAG_S, abs=0.0015)
    assert wrist.measured_s - head.measured_s == pytest.approx(0.012, abs=0.0015)
    assert wrist.latency_s == pytest.approx(LATENCY_S + 0.012, abs=0.0015)
    assert steps[0] == (1, 150) and steps[-1] == (150, 150) and head.pictures == 150


def test_a_camera_too_far_from_the_display_in_a_take_is_refused_and_one_not_in_it_is_the_takes_to_refuse(take):
    with pytest.raises(LatencyRefusal, match="too small in the picture"):
        measure_take(take, "away")
    with pytest.raises(TakeError, match="not in this take"):
        measure_take(take, "absent")


# --- installing ------------------------------------------------------------------------------------------------


def installed(directory):
    return json.loads((directory / CAMERA_LATENCY).read_text())


def test_an_install_writes_each_roles_figure_for_its_camera_with_how_it_came_to_be(tmp_path):
    entry = install(tmp_path, {"ego": ("cam0", figure(0.05))}, operator="Alex", now=NOON, run="r1")
    assert entry["files"] == [CAMERA_LATENCY] and entry["operator"] == "Alex"
    assert station_store.ledger(tmp_path)[station_store.CAMERA_LATENCY_KIND]["files"] == [CAMERA_LATENCY]
    record = installed(tmp_path)
    assert record["roles"]["ego"] == {
        "camera": "cam0",
        "measured_s": 0.05,
        "uncertainty_s": 0.001,
        "display_lag_s": None,
        "latency_s": 0.05,
        "readings": 100,
        "spread_s": 0.012,
        "refresh_s": REFRESH_S,
        "picture_row": 0.5,
        "run": "r1",
    }
    stated = provenance.read(record)
    assert stated["tool"] == provenance.CAMERA_LATENCY_MEASUREMENT and stated["schema_version"] == 1
    assert stated["install_rule"] == camera_latency.INSTALL_RULE and stated["valid_from"] == NOON.isoformat()
    assert record["calibrated_at"] == NOON.isoformat()


def test_a_later_install_replaces_its_own_role_keeps_the_others_and_archives_the_file_it_replaced(tmp_path):
    install(
        tmp_path, {"ego": ("cam0", figure(0.05)), "wrist_left": ("cam1", figure(0.06))}, operator="Alex", now=NOON
    )
    before = (tmp_path / CAMERA_LATENCY).read_bytes()
    later = NOON + timedelta(hours=1)
    install(tmp_path, {"wrist_left": ("cam1", figure(0.07))}, operator="Alex", now=later, run="r2")
    roles = installed(tmp_path)["roles"]
    assert roles["ego"]["measured_s"] == 0.05 and roles["wrist_left"]["measured_s"] == 0.07
    assert roles["ego"]["run"] != roles["wrist_left"]["run"] == "r2"
    # The earlier figures can be had back: the store archived every file it installed.
    history = tmp_path / station_store.HISTORY_DIR / "2026-03-04"
    assert before in [path.read_bytes() for path in history.iterdir()]
    assert installed(tmp_path)["provenance"]["validity"]["supersedes"]["sha256"]


def test_figures_installed_together_share_a_run_and_a_run_is_made_up_when_none_is_given(tmp_path):
    install(tmp_path, {"ego": ("cam0", figure()), "wrist_right": ("cam2", figure())}, operator="Alex", now=NOON)
    roles = installed(tmp_path)["roles"]
    assert roles["ego"]["run"] == roles["wrist_right"]["run"] and roles["ego"]["run"].startswith(
        "20260304T120000-"
    )


def test_a_camera_measured_in_another_role_loses_the_entry_of_the_role_it_had(tmp_path):
    install(tmp_path, {"wrist_left": ("cam1", figure())}, operator="Alex", now=NOON)
    install(tmp_path, {"wrist_right": ("cam1", figure())}, operator="Alex", now=NOON + timedelta(minutes=1))
    assert set(installed(tmp_path)["roles"]) == {"wrist_right"}


@pytest.mark.parametrize(
    ("role", "stamped_file"),
    [("ego", HEAD_INTRINSICS), ("ego", HEAD_EXTRINSICS), ("wrist_left", LEFT_WRIST_INTRINSICS)],
)
def test_a_figure_is_not_installed_for_a_role_whose_calibration_names_another_camera(tmp_path, role, stamped_file):
    (tmp_path / stamped_file).write_text(json.dumps({"camera": "cam9"}))
    with pytest.raises(StationStoreError) as refused:
        install(tmp_path, {role: ("cam0", figure())}, operator="Alex", now=NOON)
    said = str(refused.value)
    assert f"{stamped_file} names camera 'cam9' as the station's {camera_latency.ROLE_WORDS[role]}" in said
    assert "measured for 'cam0' in that role, so nothing was installed" in said
    assert not (tmp_path / CAMERA_LATENCY).exists() and not (tmp_path / station_store.LEDGER_NAME).exists()


def test_one_role_held_by_another_camera_keeps_every_figure_of_the_call_out(tmp_path):
    (tmp_path / LEFT_WRIST_INTRINSICS).write_text(json.dumps({"camera": "cam9"}))
    with pytest.raises(StationStoreError):
        install(tmp_path, {"ego": ("cam0", figure()), "wrist_left": ("cam1", figure())}, operator="Alex", now=NOON)
    assert not (tmp_path / CAMERA_LATENCY).exists()


@pytest.mark.parametrize("content", ['{"camera": "cam0"}', "{}", '{"camera": ""}', '{"camera": 7}', "{not json"])
def test_a_calibration_that_names_the_same_camera_or_none_holds_nothing(tmp_path, content):
    (tmp_path / HEAD_INTRINSICS).write_text(content)
    install(tmp_path, {"ego": ("cam0", figure())}, operator="Alex", now=NOON)
    assert installed(tmp_path)["roles"]["ego"]["camera"] == "cam0"


def test_an_installed_file_of_a_newer_layout_is_not_built_on(tmp_path):
    (tmp_path / CAMERA_LATENCY).write_text(json.dumps({"schema_version": 2, "roles": {}}))
    before = (tmp_path / CAMERA_LATENCY).read_bytes()
    with pytest.raises(StationStoreError, match="camera_latency.json is written in layout 2"):
        install(tmp_path, {"ego": ("cam0", figure())}, operator="Alex", now=NOON)
    assert (tmp_path / CAMERA_LATENCY).read_bytes() == before


@pytest.mark.parametrize("content", ["{not json", "[1]", '{"roles": [1, 2]}', '{"roles": {"other": {}}}'])
def test_an_installed_file_that_holds_no_usable_roles_is_replaced_and_kept_in_the_history(tmp_path, content):
    (tmp_path / CAMERA_LATENCY).write_text(content)
    install(tmp_path, {"ego": ("cam0", figure())}, operator="Alex", now=NOON)
    assert set(installed(tmp_path)["roles"]) == {"ego"}
    kept = [path.read_text() for path in (tmp_path / station_store.HISTORY_DIR / "2026-03-04").iterdir()]
    assert content in kept


@pytest.mark.parametrize("measured", [{}, {"third_eye": ("cam0", figure())}])
def test_only_a_stations_camera_roles_are_installed(tmp_path, measured):
    with pytest.raises(StationStoreError, match="for a camera role of the station"):
        install(tmp_path, measured, operator="Alex", now=NOON)
    assert not list(tmp_path.iterdir())


def test_nothing_is_installed_while_a_change_of_the_camera_roles_is_not_finished(tmp_path):
    (tmp_path / station_store.ROLE_CHANGE_JOURNAL).write_text("{}")
    with pytest.raises(StationStoreError) as refused:
        install(tmp_path, {"ego": ("cam0", figure())}, operator="Alex")
    assert str(refused.value) == station_store.INSTALL_HELD and not (tmp_path / CAMERA_LATENCY).exists()


# --- what the aligner takes from an installed record ------------------------------------------------------------


def entry(camera, measured_s, run="r1", uncertainty_s=0.001):
    return {"camera": camera, "measured_s": measured_s, "run": run, "uncertainty_s": uncertainty_s}


RECORD = {
    "roles": {
        "ego": entry("head", 0.05),
        "wrist_left": entry("left", 0.062),
        "wrist_right": entry("right", 0.045),
    }
}
CAMERAS = ["head", "left", "right"]
#: The camera in each role when the take's session was opened, by the session's own record.
THEN = {"ego": "head", "wrist_left": "left", "wrist_right": "right"}


def test_each_measured_camera_is_offset_by_its_difference_from_the_head_camera_which_has_none():
    offsets = camera_offsets(RECORD, CAMERAS, THEN)
    assert offsets == pytest.approx({"left": 0.012, "right": -0.005})
    assert camera_offsets(RECORD, CAMERAS, THEN, solved_for="head") == offsets
    # A headset calibration that names no camera has nothing to hold the record against.
    assert (
        camera_offsets(RECORD, CAMERAS, THEN, solved_for="")
        == camera_offsets(RECORD, CAMERAS, THEN, solved_for=7)
        == offsets
    )


def test_only_cameras_of_the_take_are_offset():
    assert camera_offsets(RECORD, ["head", "left", "other"], THEN) == pytest.approx({"left": 0.012})


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"roles": [1]},
        {"roles": {"wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": "head", "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("", 0.05), "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("head", True), "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("head", 5.0), "wrist_left": entry("left", 0.06)}},
        # Earlier than any frame can lie before the code it shows.
        {"roles": {"ego": entry("head", -0.07), "wrist_left": entry("left", 0.06)}},
        # A figure whose uncertainty is not stated, is no number, or is over what is installed.
        {"roles": {"ego": {"camera": "head", "measured_s": 0.05, "run": "r1"}, "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("head", 0.05, uncertainty_s="0.001"), "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("head", 0.05, uncertainty_s=0.02), "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("head", 0.05, uncertainty_s=-0.001), "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("head", 0.05, run=None), "wrist_left": entry("left", 0.06)}},
        {"roles": {"ego": entry("elsewhere", 0.05), "wrist_left": entry("left", 0.06)}},
    ],
)
def test_without_a_usable_figure_for_the_takes_head_camera_no_camera_is_offset(record):
    assert camera_offsets(record, CAMERAS, THEN) == {}


def test_a_record_measured_with_another_head_camera_than_the_headset_calibration_offsets_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(RECORD, CAMERAS, THEN, solved_for="left") == {}
    assert "was measured with 'head' as the head camera" in caplog.text


def test_a_camera_measured_in_another_run_than_the_head_camera_is_not_offset(caplog):
    record = {"roles": {**RECORD["roles"], "wrist_left": entry("left", 0.062, run="r2")}}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(record, CAMERAS, THEN) == pytest.approx({"right": -0.005})
    assert "the left wrist camera was not measured in the same run" in caplog.text


def test_figures_measured_with_another_head_camera_than_the_sessions_come_off_no_camera(caplog):
    # The roles were swapped after the measurement: the file still names the earlier head camera, 30 ms
    # quicker than the one that is the head camera now, and that difference must not come off the head camera.
    record = {"roles": {"ego": entry("head", 0.05), "wrist_left": entry("left", 0.08)}}
    swapped = {"ego": "left", "wrist_left": "head"}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(record, CAMERAS, swapped) == {}
    assert (
        "was measured with 'head' as the head camera and this session recorded 'left' in that role" in caplog.text
    )
    # The same figures in a session recorded while the roles were as measured.
    assert camera_offsets(record, CAMERAS, {"ego": "head", "wrist_left": "left"}) == pytest.approx({"left": 0.03})


@pytest.mark.parametrize("then", [{}, {"wrist_left": "left", "wrist_right": "right"}])
def test_a_session_that_does_not_say_which_camera_was_its_head_camera_offsets_none(then, caplog):
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(RECORD, CAMERAS, then) == {}
    assert "this session recorded no camera in that role" in caplog.text


def test_only_a_camera_the_session_had_in_a_wrist_role_is_offset(caplog):
    then = {"ego": "head", "wrist_right": "right"}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(RECORD, CAMERAS, then) == pytest.approx({"right": -0.005})
    assert "the left wrist camera's entry is for camera 'left', which this session recorded in no wrist role" in (
        caplog.text
    )
    # The role a camera had in the session need not be the role its figure is filed under: it is the camera's.
    crossed = {"ego": "head", "wrist_left": "right", "wrist_right": "left"}
    assert camera_offsets(RECORD, CAMERAS, crossed) == pytest.approx({"left": 0.012, "right": -0.005})


@pytest.mark.parametrize(
    ("roles", "twice"),
    [
        ({"wrist_left": entry("left", 0.062), "wrist_right": entry("left", 0.045)}, "left"),
        ({"wrist_left": entry("head", 0.07)}, "head"),
    ],
)
def test_a_camera_the_file_names_under_two_roles_is_not_offset_by_either_figure(roles, twice, caplog):
    record = {"roles": {"ego": entry("head", 0.05), **roles}}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(record, CAMERAS, THEN) == {}
    assert f"names camera {twice!r} under more than one role" in caplog.text
    # A camera named once beside it is still placed.
    record["roles"].setdefault("wrist_right", entry("right", 0.045))
    if twice == "head":
        assert camera_offsets(record, CAMERAS, THEN) == pytest.approx({"right": -0.005})


@pytest.mark.parametrize("wrist", [None, entry("elsewhere", 0.07)])
def test_a_wrist_entry_for_no_camera_of_its_own_in_the_take_is_passed_over(wrist, caplog):
    record = {"roles": {"ego": entry("head", 0.05), "wrist_left": wrist}}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(record, CAMERAS, THEN) == {}
    assert caplog.text == ""


@pytest.mark.parametrize(
    "wrist",
    [
        entry("left", "0.06"),
        entry("left", float("nan")),
        entry("left", 0.06, uncertainty_s=0.0051),
        entry("left", 0.06, uncertainty_s=None),
        entry("left", 0.06, uncertainty_s=True),
        entry("left", 1.5),
        "left",
    ],
)
def test_a_wrist_entry_edited_out_of_the_limits_a_figure_is_installed_under_offsets_nothing_and_is_said(
    wrist, caplog
):
    record = {"roles": {**RECORD["roles"], "wrist_left": wrist}}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(record, CAMERAS, THEN) == pytest.approx({"right": -0.005})
    assert "the left wrist camera's entry states no figure within the limits" in caplog.text


def test_a_difference_no_two_cameras_have_is_not_applied(caplog):
    # Each figure is one a measurement allows; together they are more than a second apart.
    record = {"roles": {"ego": entry("head", -0.06), "wrist_left": entry("left", 1.0)}}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert camera_offsets(record, CAMERAS, THEN) == {}
    assert "the left wrist camera is stated 1.060 s from the head camera" in caplog.text
    # The widest difference that is applied.
    record["roles"]["ego"] = entry("head", 0.0)
    assert camera_offsets(record, CAMERAS, THEN) == {"left": 1.0}


def test_the_wrist_entries_the_aligner_does_not_use_are_named():
    assert unused_roles(RECORD) == {} and unused_roles({}) == {} and unused_roles({"roles": [1]}) == {}
    other_run = {"roles": {**RECORD["roles"], "wrist_left": entry("left", 0.062, run="r2")}}
    assert unused_roles(other_run) == {"wrist_left": camera_latency.NOT_OF_ONE_RUN}
    edited = {"roles": {**RECORD["roles"], "wrist_right": entry("right", 0.045, uncertainty_s=0.5)}}
    assert unused_roles(edited) == {"wrist_right": camera_latency.OUT_OF_LIMITS}
    # With no usable figure for the head camera every wrist entry is unused; the head's own never is named.
    no_head = {"roles": {"wrist_left": entry("left", 0.06), "wrist_right": None}}
    assert unused_roles(no_head) == {"wrist_left": camera_latency.NO_HEAD_FIGURE}
    head_edited = {"roles": {**RECORD["roles"], "ego": entry("head", 0.05, uncertainty_s=0.5)}}
    assert set(unused_roles(head_edited).values()) == {camera_latency.NO_HEAD_FIGURE}
    # An entry's own fault is the one said, also where the head camera has no figure.
    both = {"roles": {"wrist_left": entry("left", 5.0)}}
    assert unused_roles(both) == {"wrist_left": camera_latency.OUT_OF_LIMITS}
    assert unused_roles({"roles": {"ego": entry("head", 0.05)}}) == {}


def test_what_an_install_wrote_is_what_the_aligner_reads(tmp_path):
    measured = {"ego": ("head", figure(0.05)), "wrist_left": ("left", figure(0.058))}
    install(tmp_path, measured, operator="Alex", now=NOON)
    assert camera_offsets(session_record(tmp_path), CAMERAS, THEN) == pytest.approx({"left": 0.008})


def test_a_session_without_the_file_or_with_one_that_cannot_be_read_states_no_record(tmp_path, caplog):
    assert session_record(tmp_path) is None
    (tmp_path / CAMERA_LATENCY).write_text("{not json")
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.camera_latency"):
        assert session_record(tmp_path) is None
    assert "no camera is offset from the head camera" in caplog.text
