# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take too short for its camera's rate to be measured is not rejected for that rate, and a camera that
recorded a fraction of a take that lasted is, however good its rate while it ran.

Rejecting a take removes its media, so the rate rule measures a rate only over frames spanning ten frame
intervals of the camera's expected rate, and counts a camera's frames against the take's length only in a take
of thirteen intervals or more. Takes on both sides are recorded through the real service; the files of the ones
that are kept are checked to be there, and the media of the ones that are rejected to be gone.

Takes are built in the test (see synthetic.py).
"""

import numpy as np
import pytest
from synthetic import CAMERA, make_config, record

from recording_service import (
    Disposition,
    NumericSample,
    Outcome,
    PixelFormat,
    QcDecision,
    RecordingService,
    VideoSample,
)

INTERVAL = 1.0 / CAMERA.fps


def _take(
    frames_due: int,
    dropped: tuple[int, ...] = (),
    start: float = 100.0,
    seconds: float | None = None,
    late: float = 0.0,
):
    """A take whose camera had ``frames_due`` frames to deliver at its rate and dropped the ones listed.

    The tracker moves throughout and covers the same span, or ``seconds`` when the take lasted longer than the
    camera's frames. ``late`` is how many frame intervals after the take's first sample the camera began.
    """
    samples = []
    span = max(frames_due - 1, 1) * INTERVAL if seconds is None else seconds
    for i in range(int(span * 60) + 2):
        pose = np.eye(4)
        pose[0, 3] = 0.01 * i
        at = start + min(i / 60.0, span)
        samples.append(NumericSample("tracker", at, at, {"pose": pose}))
    for i in range(frames_due):
        if i not in dropped:
            image = np.full((48, 64, 3), i % 255, dtype=np.uint8)
            at = start + (late + i) * INTERVAL
            samples.append(VideoSample("cam", image, PixelFormat.BGR8, at, at))
    return sorted(samples, key=lambda sample: sample.capture_time)


def _results(result):
    return {check.name: check for check in result.capture_quality.check_results}


async def _recorder(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out", quarantine=True)))
    await service.open_session()
    return service


async def test_a_take_with_one_camera_frame_is_kept_and_told_it_is_too_short_not_removed_as_zero_fps(
    tmp_path, own
):
    service = await _recorder(tmp_path, own)
    result = await record(service, _take(1))
    assert (result.disposition, result.qc_decision) == (Disposition.KEPT, QcDecision.PASSED)
    assert (result.final_path / "cam.mp4").is_file() and result.pending_path is None
    results = _results(result)
    assert results["camera_min_fps:cam"].outcome is Outcome.PASSED
    assert results["camera_min_fps:cam"].evidence == ("too short to measure a rate",)
    assert results["camera_rate_measurable:cam"].outcome is Outcome.FAILED
    warnings = result.capture_quality.warnings
    assert (
        "cam: 1 frame(s) over 0.00s is too short to measure a rate (it takes 10 frame intervals, 0.33s)"
        in warnings
    )
    assert any(warning.startswith("the take lasted 0.") and "outside 1.0s" in warning for warning in warnings)


async def test_seven_of_eight_frames_in_a_quarter_second_are_kept(tmp_path, own):
    """The rate over those seven frames is under the minimum, and one frame is all that separates it."""
    service = await _recorder(tmp_path, own)
    result = await record(service, _take(8, dropped=(4,)))
    assert (result.disposition, result.qc_decision) == (Disposition.KEPT, QcDecision.PASSED)
    assert (result.final_path / "cam.mp4").is_file()


@pytest.mark.parametrize(
    ("frames_due", "dropped", "disposition", "decision"),
    [
        (10, (1, 3, 5, 7), Disposition.KEPT, QcDecision.PASSED),  # nine intervals: not judged
        (11, (1, 3, 5, 7, 9), Disposition.REJECTED, QcDecision.REJECTED_CAMERA),  # ten intervals: judged
    ],
    ids=["just under the threshold", "at the threshold"],
)
async def test_a_starved_camera_is_judged_from_ten_frame_intervals_on(
    tmp_path, own, frames_due, dropped, disposition, decision
):
    service = await _recorder(tmp_path, own)
    result = await record(service, _take(frames_due, dropped))
    assert (result.disposition, result.qc_decision) == (disposition, decision)
    session = service.snapshot().session.session_path
    if disposition is Disposition.REJECTED:
        assert not (session / "episode_0.pending").exists() and not (session / "episode_0").exists()
        assert _results(result)["camera_min_fps:cam"].measurements["fps"] == pytest.approx(15.0)
    else:
        assert (session / "episode_0" / "cam.mp4").is_file()


@pytest.mark.parametrize(
    ("label", "frames_due", "dropped", "seconds", "said"),
    [
        ("one frame in a 2 s take", 1, (), 2.0, "cam: 1 frame(s) recorded of the 60.0 a 2.00s take holds"),
        (
            "nine frames in the first 0.27 s of a 2 s take",
            9,
            (),
            2.0,
            "cam: 9 frame(s) recorded of the 60.0 a 2.00s take holds",
        ),
        (
            "one frame in a take of half a second",
            1,
            (),
            0.5,
            "cam: 1 frame(s) recorded of the 15.0 a 0.50s take holds",
        ),
    ],
)
async def test_a_camera_that_delivered_next_to_nothing_in_a_take_that_lasted_is_rejected_and_its_media_removed(
    tmp_path, own, label, frames_due, dropped, seconds, said
):
    service = await _recorder(tmp_path, own)
    result = await record(service, _take(frames_due, dropped, seconds=seconds))
    assert (result.disposition, result.qc_decision) == (Disposition.REJECTED, QcDecision.REJECTED_CAMERA), label
    (issue,) = _results(result)["camera_min_fps:cam"].issues
    needed = 0.86 * (seconds * CAMERA.fps - 3)
    assert issue.startswith(said) and issue.endswith(f"at {CAMERA.fps} fps (needs {needed:.1f})")
    session = service.snapshot().session.session_path
    assert not (session / "episode_0.pending").exists() and not (session / "episode_0").exists()
    assert result.final_path is None and result.pending_path is None


@pytest.mark.parametrize("late", [0.0, 80.0], ids=["the first ten intervals", "the last ten intervals"])
async def test_a_camera_that_ran_at_full_rate_for_a_ninth_of_the_take_is_rejected_and_its_media_removed(
    tmp_path, own, late
):
    """Ten intervals of frames in a take of ninety: the rate over the camera's own frames is perfect."""
    service = await _recorder(tmp_path, own)
    result = await record(service, _take(11, seconds=90 * INTERVAL, late=late))
    assert (result.disposition, result.qc_decision) == (Disposition.REJECTED, QcDecision.REJECTED_CAMERA)
    camera = _results(result)["camera_min_fps:cam"]
    assert camera.measurements["fps"] == pytest.approx(CAMERA.fps) and camera.measurements["frames"] == 11
    assert camera.measurements["take_frames"] == pytest.approx(90.0)
    session = service.snapshot().session.session_path
    assert not (session / "episode_0.pending").exists() and not (session / "episode_0").exists()


async def test_a_camera_that_lost_nothing_and_started_three_intervals_late_is_kept_in_a_take_just_over_the_floor(
    tmp_path, own
):
    service = await _recorder(tmp_path, own)
    result = await record(service, _take(10, seconds=13.1 * INTERVAL, late=3.2))
    assert (result.disposition, result.qc_decision) == (Disposition.KEPT, QcDecision.PASSED)
    assert (result.final_path / "cam.mp4").is_file()
    assert _results(result)["camera_min_fps:cam"].measurements["frames"] == 10


async def test_a_take_just_over_the_floor_whose_camera_is_healthy_is_kept(tmp_path, own):
    """Twelve intervals of take, the camera's ten frames one interval in from each end: all there could be."""
    service = await _recorder(tmp_path, own)
    samples = _take(10, seconds=11.5 * INTERVAL)
    shifted = [
        sample
        if isinstance(sample, NumericSample)
        else VideoSample(
            "cam",
            sample.image,
            sample.pixel_format,
            sample.capture_time + INTERVAL,
            sample.receive_time + INTERVAL,
        )
        for sample in samples
    ]
    result = await record(service, sorted(shifted, key=lambda sample: sample.capture_time))
    assert (result.disposition, result.qc_decision) == (Disposition.KEPT, QcDecision.PASSED)
    assert (result.final_path / "cam.mp4").is_file()
