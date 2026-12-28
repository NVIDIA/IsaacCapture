# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Capture session facts attached to a take: written with the kept episode's attributes and validated."""

import pytest
import zarr
from synthetic import make_config, submit_all, take_samples

from recording_service import (
    Disposition,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    QcConfig,
    RecordingService,
    ServiceConfig,
    StateError,
)

FACTS = {"session_id": "s1", "clock": {"kind": "monotonic"}, "unavailable": ["exposure_gain"]}


def _config(tmp_path) -> ServiceConfig:
    return ServiceConfig(
        output_root=tmp_path / "out",
        numeric_sources=(NumericSourceSpec("pose", (FieldSpec("v", "float64"),)),),
        video_sources=(),
        qc=QcConfig(required_sources=("pose",)),
    )


async def _take(service: RecordingService, facts):
    episode = await service.start_episode("t")
    if facts is not None:
        service.set_episode_capture_session(episode.episode_id, facts)
    for i in range(3):
        service.submit_sample(episode.episode_id, NumericSample("pose", 1.0 + i, 1.0 + i, {"v": float(i)}))
    result = await service.stop_episode(episode.episode_id)
    return dict(zarr.open_group(str(result.final_path), mode="r").attrs)


async def test_capture_session_is_written_to_the_kept_attributes_and_not_to_the_next_take(tmp_path, own):
    service = own(RecordingService(_config(tmp_path)))
    await service.open_session()
    assert (await _take(service, FACTS))["capture_session"] == FACTS
    assert "capture_session" not in await _take(service, None)


async def test_a_non_serializable_value_is_refused_and_nothing_is_stored(tmp_path, own):
    service = own(RecordingService(_config(tmp_path)))
    await service.open_session()
    episode = await service.start_episode("t")
    with pytest.raises(TypeError):
        service.set_episode_capture_session(episode.episode_id, {"bad": object()})
    await service.discard_episode(episode.episode_id)


async def test_capture_session_for_an_unknown_episode_is_refused(tmp_path, own):
    service = own(RecordingService(_config(tmp_path)))
    await service.open_session()
    with pytest.raises(StateError, match="no active episode"):
        service.set_episode_capture_session("not-an-episode", FACTS)


@pytest.mark.parametrize(("quarantine", "set_apart"), [(True, True), (False, False)])
async def test_a_take_the_capture_checks_marked_bad_carries_the_capture_session_wherever_it_is_put(
    tmp_path, own, quarantine, set_apart
):
    # A take whose tracked pose never changes is marked bad: set apart in quarantine, or kept and flagged.
    service = own(RecordingService(make_config(tmp_path / "out", quarantine=quarantine)))
    await service.open_session()
    episode = await service.start_episode("t", "op")
    service.set_episode_capture_session(episode.episode_id, FACTS)
    await submit_all(service, episode.episode_id, take_samples(frozen=True))
    result = await service.stop_episode(episode.episode_id)
    assert (result.disposition is Disposition.QUARANTINED) is set_apart
    where = result.quarantine_path if set_apart else result.final_path
    attrs = zarr.open_group(str(where), mode="r").attrs
    assert attrs["bad_episode"] is True and attrs["quarantined"] is set_apart
    # What the capture side said of the take is kept with it: a take set apart is looked at later to see why.
    assert attrs["capture_session"] == FACTS
