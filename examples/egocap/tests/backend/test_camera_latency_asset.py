# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# The camera latency file is copied into every session, and its name is no part of the configuration a take is
# held to: a station that gains the file's name with an upgrade still finishes the takes it left waiting.

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from egocap.calibration.files import CAMERA_LATENCY
from egocap_web import app as app_module
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import native_recorder
from recording_service import recording_service as service_module
from tests.backend import qc_takes
from tests.backend.test_takes_left_behind_wire import _context, _send, _take

BEFORE = tuple(name for name in app_module._STATION_CALIBRATION_FILES if name != CAMERA_LATENCY)


def _configuration(root: Path, opens_sessions: bool = True):
    monitor = SimpleNamespace(camera_descriptors=(qc_takes.CAMERA,), native=SimpleNamespace(started=None))
    return app_module._recording_config_factory(
        monitor, qc_takes.STATION, root, video_encoder="opencv_mp4v", opens_sessions=opens_sessions
    )


def _backend(root: Path) -> RecordingSessionCoordinator:
    return RecordingSessionCoordinator(
        _configuration(root),
        scan_config_factory=_configuration(root, opens_sessions=False),
        queue_capacity=8192,
        readiness_check=qc_takes.ALWAYS_READY,
        watch_seconds=0.0,
    )


def test_the_latency_file_is_a_stations_file_left_out_of_the_configuration_and_the_others_are_part_of_it():
    assets = {asset.name: asset for asset in app_module._station_calibration_assets()}
    assert list(assets) == list(app_module._STATION_CALIBRATION_FILES) and CAMERA_LATENCY in assets
    assert not assets[CAMERA_LATENCY].in_configuration and not assets[CAMERA_LATENCY].required
    assert all(asset.in_configuration for name, asset in assets.items() if name != CAMERA_LATENCY)
    assert app_module._OUTSIDE_CONFIGURATION <= set(app_module._STATION_CALIBRATION_FILES)


def test_naming_the_latency_file_makes_no_other_configuration(tmp_path, monkeypatch):
    now = _configuration(tmp_path)()
    assert CAMERA_LATENCY in [asset.name for asset in now.calibration_assets]
    monkeypatch.setattr(app_module, "_STATION_CALIBRATION_FILES", BEFORE)
    before = _configuration(tmp_path)()
    assert CAMERA_LATENCY not in [asset.name for asset in before.calibration_assets]
    assert service_module._digest(before) == service_module._digest(now)
    assert service_module._layout_digest(before) == service_module._layout_digest(now)


async def test_a_take_left_waiting_before_the_latency_file_was_named_is_recovered_by_a_backend_that_names_it(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    # A backend from before the file: the same configuration with its name left out. Its good take is stopped
    # between its checks and its rename, which leaves it to be recovered.
    with monkeypatch.context() as earlier_build:
        earlier_build.setattr(app_module, "_STATION_CALIBRATION_FILES", BEFORE)
        earlier = _context(_backend(root))
        with monkeypatch.context() as patched:
            patched.setattr(
                native_recorder, "write_episode_attributes", lambda *_: (_ for _ in ()).throw(OSError("io error"))
            )
            (left,) = (await _take(earlier))["pending_takes"]
        assert (left["phase"], left["recoverable"]) == ("CHECKED", True)
        await earlier.coordinator.close(final=True)
    episode = left["episode_id"]

    later = _context(_backend(root))
    await later.coordinator.refresh_pending()
    (row,) = later.snapshot()["pending_takes"]
    assert (row["episode_id"], row["recoverable"]) == (episode, True)
    reply = await _send(later, "recover_pending", episode_id=episode)
    assert reply["outcome"] == "ok", reply["reason"]
    assert reply["snapshot"]["last_result"]["disposition"] == "KEPT" and later.snapshot()["pending_takes"] == []
    await later.coordinator.close(final=True)
