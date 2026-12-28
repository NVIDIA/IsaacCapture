# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import logging

import pytest

from egocap.calibration import camera_lag
from egocap.calibration.board import CalibrationError
from egocap.calibration.camera_lag import (
    CAMERA_LAG_KEY,
    LATENCY_UNKNOWN,
    MAX_CAMERA_LAG_S,
    TRACKING_LATENCY_KEY,
    CameraLag,
    CameraLagError,
    camera_lag_of_take,
)
from egocap.calibration.files import HEAD_EXTRINSICS
from egocap.calibration.take import MAX_TRACKING_LATENCY_S

#: Values that go onto a time and come off it again without rounding.
LAG_S = 0.125
LATENCY_S = 0.0625


def test_the_keys_are_the_ones_the_headset_calibration_writes_into_the_extrinsics_file():
    assert (CAMERA_LAG_KEY, TRACKING_LATENCY_KEY) == ("camera_latency_s", "tracking_latency_s")
    assert camera_lag.logger.name == "isaaccapture.egocap.camera_lag"


@pytest.mark.parametrize(
    ("solved_under_s", "recorded_under_s"),
    [
        # A latency was given to the station after the headset was calibrated, and taken out of it again.
        (0.0, LATENCY_S),
        (LATENCY_S, 0.0),
        (LATENCY_S / 2, LATENCY_S),
        (LATENCY_S, LATENCY_S),
        (0.0, 0.0),
    ],
)
def test_a_lag_stored_with_its_tracking_latency_is_moved_by_what_the_latency_has_changed_by(
    solved_under_s, recorded_under_s, caplog
):
    caplog.set_level(logging.INFO, logger=camera_lag.logger.name)
    # The calibration's take had its tracking times moved earlier by the latency of that day, so the lag it
    # found is the camera's own plus that latency.
    record = {CAMERA_LAG_KEY: LAG_S + solved_under_s, TRACKING_LATENCY_KEY: solved_under_s}
    lag = camera_lag_of_take(record, recorded_under_s)
    assert lag == CameraLag(LAG_S + recorded_under_s, LAG_S + solved_under_s, solved_under_s, recorded_under_s)
    assert lag.stated and type(lag.seconds) is float
    assert caplog.text == ""


@pytest.mark.parametrize(
    ("stored", "seconds"),
    [(0, 0.0), (0.0333, 0.0333), (-0.02, -0.02), (1, 1.0), (-1.0, -1.0), (MAX_CAMERA_LAG_S, 1.0)],
)
def test_a_stored_lag_of_up_to_a_second_either_way_is_believed_whichever_kind_of_number_states_it(
    stored, seconds, caplog
):
    lag = camera_lag_of_take({CAMERA_LAG_KEY: stored, TRACKING_LATENCY_KEY: 0}, 0.0)
    assert (lag.seconds, lag.stored_s, lag.stated) == (seconds, seconds, True)
    assert type(lag.seconds) is float and type(lag.stored_s) is float
    assert caplog.text == ""


@pytest.mark.parametrize(
    "stored", ["0.05", True, float("nan"), float("inf"), -float("inf"), 1.001, -1.5, 10**400, [0.05], {"s": 0.05}]
)
def test_a_stored_lag_that_is_no_plausible_lag_is_not_believed_and_the_log_says_so(stored, caplog):
    # Whatever the take says: with no lag to move, its tracking latency does not come into it.
    for recorded_under_s in (None, 0.0, LATENCY_S):
        lag = camera_lag_of_take({CAMERA_LAG_KEY: stored, TRACKING_LATENCY_KEY: 0.0}, recorded_under_s)
        assert lag == CameraLag(0.0) and not lag.stated
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 3
    assert f"{HEAD_EXTRINSICS} states no usable camera_latency_s" in caplog.text
    assert "paired with tracking unshifted" in caplog.text


@pytest.mark.parametrize("record", [{}, {CAMERA_LAG_KEY: None}, {TRACKING_LATENCY_KEY: 0.0}])
def test_a_record_that_states_no_lag_or_a_null_one_means_none_and_is_nothing_to_warn_about(record, caplog):
    caplog.set_level(logging.INFO, logger=camera_lag.logger.name)
    for recorded_under_s in (None, LATENCY_S):
        lag = camera_lag_of_take(record, recorded_under_s)
        assert lag == CameraLag(0.0, None, None, None) and not lag.stated
    assert caplog.text == ""


def test_a_stored_lag_of_zero_is_a_stated_lag_and_not_the_lack_of_one():
    lag = camera_lag_of_take({CAMERA_LAG_KEY: 0.0, TRACKING_LATENCY_KEY: 0.0}, 0.0)
    assert lag == CameraLag(0.0, 0.0, 0.0, 0.0) and lag.stated
    assert not CameraLag(0.0).stated


@pytest.mark.parametrize(
    "stated",
    [
        {},
        {TRACKING_LATENCY_KEY: None},
        {TRACKING_LATENCY_KEY: "0.0625"},
        {TRACKING_LATENCY_KEY: True},
        {TRACKING_LATENCY_KEY: float("nan")},
        {TRACKING_LATENCY_KEY: -0.01},
        {TRACKING_LATENCY_KEY: MAX_TRACKING_LATENCY_S + 0.5},
        {TRACKING_LATENCY_KEY: 10**400},
        {TRACKING_LATENCY_KEY: [0.0]},
    ],
)
@pytest.mark.parametrize("recorded_under_s", [None, 0.0, LATENCY_S])
def test_a_lag_whose_record_does_not_say_which_tracking_latency_it_was_measured_under_is_used_as_stored(
    stated, recorded_under_s, caplog
):
    caplog.set_level(logging.INFO, logger=camera_lag.logger.name)
    lag = camera_lag_of_take({CAMERA_LAG_KEY: LAG_S, **stated}, recorded_under_s)
    # Nothing to hold the take's latency against: the lag is neither moved nor refused, and the log says so.
    assert lag == CameraLag(LAG_S, LAG_S, None, recorded_under_s)
    (record,) = caplog.records
    assert record.levelno == logging.INFO
    assert f"{HEAD_EXTRINSICS} does not state the tracking_latency_s its camera lag was measured under" in (
        record.getMessage()
    )


@pytest.mark.parametrize("solved_under_s", [0, 0.0, 0.02, MAX_TRACKING_LATENCY_S])
def test_a_take_that_does_not_say_its_tracking_latency_is_refused_a_lag_stored_for_a_stated_one(
    solved_under_s, caplog
):
    caplog.set_level(logging.INFO, logger=camera_lag.logger.name)
    with pytest.raises(CameraLagError) as refusal:
        camera_lag_of_take({CAMERA_LAG_KEY: 0.05, TRACKING_LATENCY_KEY: solved_under_s}, None)
    # The sentence is shown to an operator as it stands, and a calibration error is how the tools carry one.
    assert str(refusal.value) == LATENCY_UNKNOWN and isinstance(refusal.value, CalibrationError)
    assert "Record the take again." in LATENCY_UNKNOWN
    assert caplog.text == ""
    # What the recorder writes is believed: a latency taken off the times, or none configured at all.
    assert camera_lag_of_take({CAMERA_LAG_KEY: 0.05, TRACKING_LATENCY_KEY: 0.0}, 0.02).seconds == 0.07
    assert camera_lag_of_take({CAMERA_LAG_KEY: 0.05, TRACKING_LATENCY_KEY: 0.0}, 0.0).seconds == 0.05
