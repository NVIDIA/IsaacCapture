# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take's record and metadata say whether its capture was synthetic, as the service was told at its start.

Takes are built in the test (see synthetic.py) and recorded through the real service.
"""

import json

import pytest
import zarr
from synthetic import make_config, submit_all, take_samples

import recording_service.native_recorder as native
from egocap.recording.episode_layout import manifest_path, read_manifest
from recording_service import Disposition, RecordingService


async def _record(service, **start):
    episode = await service.start_episode("t", "op", **start)
    await submit_all(service, episode.episode_id, take_samples())
    return await service.stop_episode(episode.episode_id)


@pytest.mark.parametrize("told", [True, False])
async def test_a_take_says_what_the_service_was_told_about_its_capture(tmp_path, own, told):
    service = own(RecordingService(make_config(tmp_path / "out")))
    session = await service.open_session()
    result = await _record(service, synthetic_capture=told)
    assert result.disposition is Disposition.KEPT
    assert read_manifest(manifest_path(session.session_path, 0)).synthetic_capture is told
    assert zarr.open_group(str(result.final_path), mode="r").attrs["synthetic_capture"] is told


async def test_a_take_started_without_a_word_about_its_capture_says_nothing(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out")))
    session = await service.open_session()
    result = await _record(service)
    assert read_manifest(manifest_path(session.session_path, 0)).synthetic_capture is None
    assert "synthetic_capture" not in zarr.open_group(str(result.final_path), mode="r").attrs


async def test_a_synthetic_take_recovered_after_a_restart_is_still_one(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root)))
    session = await service.open_session()
    real_check = native.check_episode
    monkeypatch.setattr(native, "check_episode", lambda *_: (_ for _ in ()).throw(OSError("busy")))
    left = await _record(service, synthetic_capture=True)
    assert left.disposition is Disposition.RECOVERY_REQUIRED
    await service.close()
    monkeypatch.setattr(native, "check_episode", real_check)
    # The restarted service is told nothing: what the take said at its start is what it still says.
    restarted = own(RecordingService(make_config(root)))
    await restarted.open_session(session.session_id)
    recovered = await restarted.recover_episode(left.episode_id)
    assert recovered.disposition is Disposition.KEPT
    assert json.loads(manifest_path(session.session_path, 0).read_text())["synthetic_capture"] is True
    assert zarr.open_group(str(recovered.final_path), mode="r").attrs["synthetic_capture"] is True
