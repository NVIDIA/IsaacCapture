# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A required source that says which of its rows are data is held to having one, whatever the capture policy.

A source may keep a row for a device that was not tracked, its joint stack all zero. ``QcConfig.posed_rows``
names the stacks a row must hold a pose in to count. A take with rows of the other kind alone is rejected by
the integrity check, so no capture switch lets it through.
"""

import numpy as np
import pytest
import zarr
from synthetic import CAMERA, CAPTURE, take_samples

import recording_service.native_recorder as native
from recording_service import (
    Disposition,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    QcConfig,
    QcDecision,
    RecordingService,
    ServiceConfig,
    VideoSample,
)

#: A tracker whose row holds a stack of two joints.
STACK = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (2, 4, 4)),))
FINDING = "tracker: required source has no row in which pose holds a pose"


def _config(root, *, capture, posed=True):
    qc = QcConfig(
        required_sources=("tracker", "cam"), capture=capture, posed_rows=(("tracker", ("pose",)),) if posed else ()
    )
    return ServiceConfig(root, (STACK,), (CAMERA,), qc=qc)


def _samples(posed_rows=()):
    """A take whose tracker rows hold a pose only at the indices of ``posed_rows``."""
    samples, index = [], 0
    for sample in take_samples():
        if isinstance(sample, VideoSample):
            samples.append(sample)
            continue
        stack = np.zeros((2, 4, 4))
        if index in posed_rows:
            stack[:] = sample.fields["pose"]
        samples.append(NumericSample("tracker", sample.capture_time, sample.receive_time, {"pose": stack}))
        index += 1
    return samples


async def _recorded(service, samples):
    await service.open_session()
    episode = await service.start_episode("t", "op")
    for sample in samples:
        service.submit_sample(episode.episode_id, sample)
    return await service.stop_episode(episode.episode_id)


@pytest.mark.parametrize("capture", [CAPTURE, None], ids=["judged", "capture-checks-off"])
async def test_a_take_whose_required_rows_hold_no_pose_is_rejected_with_or_without_capture_checks(
    tmp_path, own, capture
):
    service = own(RecordingService(_config(tmp_path / "out", capture=capture)))
    result = await _recorded(service, _samples())
    assert result.disposition is Disposition.REJECTED and result.qc_decision is QcDecision.SKIPPED
    assert result.quality.issues == (FINDING,) and result.capture_quality is None


async def test_one_row_with_a_pose_is_data_and_the_take_goes_on_to_the_capture_checks(tmp_path, own):
    service = own(RecordingService(_config(tmp_path / "out", capture=CAPTURE)))
    result = await _recorded(service, _samples(posed_rows=(7,)))
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    assert result.capture_quality.warnings == ("tracker: only 1 of 41 rows hold a pose",)


async def test_a_source_that_does_not_ask_for_a_pose_keeps_such_a_take(tmp_path, own):
    service = own(RecordingService(_config(tmp_path / "out", capture=None, posed=False)))
    result = await _recorded(service, _samples())
    assert result.disposition is Disposition.KEPT and result.quality.issues == ()


async def test_a_take_whose_pose_array_came_out_short_is_rejected_and_not_left_waiting(tmp_path, own, monkeypatch):
    real_check = native.check_episode

    def shorten_then_check(pending_dir, *args):
        pose = zarr.open_group(str(pending_dir), mode="r+")["tracker"]["pose"]
        pose.resize((pose.shape[0] - 3, *pose.shape[1:]))
        return real_check(pending_dir, *args)

    monkeypatch.setattr(native, "check_episode", shorten_then_check)
    service = own(RecordingService(_config(tmp_path / "out", capture=CAPTURE)))
    result = await _recorded(service, _samples(posed_rows=range(41)))
    assert result.disposition is Disposition.REJECTED
    assert any("tracker: array lengths differ" in issue for issue in result.quality.issues)
    assert service.pending_episodes() == ()
