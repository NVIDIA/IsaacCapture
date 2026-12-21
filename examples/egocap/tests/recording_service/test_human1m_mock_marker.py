# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a Human-1M shard says about generated data, through the launcher's own path and the real writer.

A take's synthetic flag is sealed at the stop, so the shard's mock marker is written then, through the format's
attribute hook; these tests read what actually reaches the published shard.
"""

import json
import shutil

import pytest
from data_quality_toolkit.human1m.reader import open_shard
from test_human1m_live_end_to_end import (
    MANUS,
    PICO,
    World,
    _coordinator,
    _samples,
    _write_calibration,
)

from egocap.recording.episode_layout import read_manifest
from recording_service import QcDecision, RecordingService
from recording_service.human1m_recorder import SHARD_DIR, Human1MFormat

pq = pytest.importorskip("pyarrow.parquet")

pytestmark = pytest.mark.skipif(
    shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None, reason="ffprobe/ffmpeg are not on PATH"
)
MOCK_KEY = "recorded_with_mock_data"


def _info(final_path) -> dict:
    return json.loads((final_path / "meta" / "info.json").read_text())


async def _take(tmp_path, monkeypatch, mock):
    """One Human-1M take whose tracking descriptor declared the ``mock`` sources generated."""
    calibration, root = tmp_path / "cal", tmp_path / "out"
    _write_calibration(calibration)
    coordinator = _coordinator(root, calibration, monkeypatch)
    await coordinator.open()
    coordinator.set_task("wipe")
    episode = await coordinator.start_episode()
    service = coordinator._service
    # The coordinator hands the service its provenance at the stop; this stands in for the validated descriptor.
    coordinator._take_tracking_mock = frozenset(mock)
    for sample in _samples(World()):
        service.submit_sample(episode.episode_id, sample)
    result = await coordinator.stop_episode(episode.episode_id)
    await coordinator.close()
    (path,) = root.rglob(".recording/episode_*.json")
    return result, read_manifest(path)


def _published(result):
    """The directory a finished take's shard was published into, kept or set apart."""
    return result.final_path or result.quarantine_path


async def test_a_take_with_a_generated_source_says_so_in_its_manifest_and_is_flagged_without_a_policy(
    tmp_path, monkeypatch
):
    result, manifest = await _take(tmp_path, monkeypatch, {PICO})
    assert manifest.synthetic_capture is True
    # This station configures no capture checks; the one synthetic check still judges the take.
    assert result.qc_decision is QcDecision.FLAGGED_BAD


async def test_a_generated_take_carries_the_marker_in_its_published_shard(tmp_path, monkeypatch):
    result, _ = await _take(tmp_path, monkeypatch, {PICO})
    extensions = _info(_published(result))["isaac_capture_extensions"]
    assert extensions[MOCK_KEY] is True


def _devices(result) -> dict[str, dict]:
    """The published shard's declared hand devices by type, read through the public reader."""
    shard = open_shard(_published(result))
    return {d["type"]: d for d in shard.data_sources["hands"]["devices"] if d["side"] == "left"}


@pytest.mark.parametrize(
    ("generated", "glove_mock", "controller_mock"),
    [({PICO}, False, True), ({MANUS}, True, False), ({PICO, MANUS}, True, True)],
)
async def test_each_hand_device_in_the_shard_is_marked_by_its_own_source(
    tmp_path, monkeypatch, generated, glove_mock, controller_mock
):
    result, manifest = await _take(tmp_path, monkeypatch, generated)
    assert manifest.synthetic_sources == sorted(generated)
    devices = _devices(result)
    assert (devices["glove"]["mock"], devices["controller"]["mock"]) == (glove_mock, controller_mock)
    assert _info(_published(result))["isaac_capture_extensions"][MOCK_KEY] is True


async def test_a_generated_camera_alone_marks_no_hand_device_mock(tmp_path, monkeypatch):
    result, manifest = await _take(tmp_path, monkeypatch, {"head"})
    assert manifest.synthetic_sources == ["head"]
    assert {d["mock"] for d in _devices(result).values()} == {False}
    assert _info(_published(result))["isaac_capture_extensions"][MOCK_KEY] is True


def _cameras(result) -> dict[str, dict]:
    """The published shard's declared cameras by view ID, read through the public reader."""
    return open_shard(_published(result)).data_sources["cameras"]


@pytest.mark.parametrize(("generated", "mocked"), [({"head"}, {"main"}), ({"side"}, {"side"}), ({PICO}, set())])
async def test_each_camera_view_in_the_shard_is_marked_by_its_own_source(tmp_path, monkeypatch, generated, mocked):
    result, _ = await _take(tmp_path, monkeypatch, generated)
    cameras = _cameras(result)
    assert {view: camera["mock"] for view, camera in cameras.items()} == {
        f"observation.images.{name}": name in mocked for name in ("main", "side")
    }


async def test_a_real_take_declares_no_cameras(tmp_path, monkeypatch):
    result, _ = await _take(tmp_path, monkeypatch, set())
    assert "cameras" not in (open_shard(_published(result)).data_sources or {})


async def test_a_synthetic_take_that_names_no_sources_leaves_the_devices_unspecified(tmp_path, monkeypatch):
    # A take sealed before the sources were named says only that something was generated.
    result, _ = await _take(tmp_path, monkeypatch, {PICO})
    container = tmp_path / "container"
    shutil.copytree(_published(result), container / SHARD_DIR)
    info_path = container / SHARD_DIR / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    for device in info["isaac_capture_extensions"]["data_sources"]["hands"]["devices"]:
        del device["mock"]
    del info["isaac_capture_extensions"][MOCK_KEY]
    info_path.write_text(json.dumps(info))
    Human1MFormat().write_attributes(container, {"synthetic_capture": True})
    shard = open_shard(container / SHARD_DIR)
    assert all("mock" not in d for d in shard.data_sources["hands"]["devices"])
    assert shard.recorded_with_mock_data is True


async def test_a_real_take_carries_no_mock_marker_in_its_shard(tmp_path, monkeypatch):
    result, manifest = await _take(tmp_path, monkeypatch, set())
    assert manifest.synthetic_capture is False
    assert result.qc_decision is QcDecision.SKIPPED
    assert MOCK_KEY not in json.dumps(_info(_published(result)))


async def test_a_take_whose_provenance_was_never_handed_over_carries_no_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(RecordingService, "set_episode_mock_sources", lambda *_: None)
    result, manifest = await _take(tmp_path, monkeypatch, {PICO})
    assert manifest.synthetic_capture is None
    assert MOCK_KEY not in json.dumps(_info(_published(result)))


async def test_writing_the_attributes_again_changes_nothing(tmp_path, monkeypatch):
    result, _ = await _take(tmp_path, monkeypatch, {PICO})
    # A container as the recorder leaves it, holding the marked info the take was published with.
    meta = tmp_path / "container" / SHARD_DIR / "meta"
    meta.mkdir(parents=True)
    info_path = meta / "info.json"
    info_path.write_text(json.dumps(_info(_published(result))))
    before = info_path.read_bytes()
    format_ = Human1MFormat()
    format_.write_attributes(info_path.parents[2], {"synthetic_capture": True})
    format_.write_attributes(info_path.parents[2], {"synthetic_capture": True})
    assert json.loads(info_path.read_bytes()) == json.loads(before)
    # A real or unknown attribute set never touches it either.
    format_.write_attributes(info_path.parents[2], {"synthetic_capture": False})
    format_.write_attributes(info_path.parents[2], {})
    assert json.loads(info_path.read_bytes()) == json.loads(before)


def test_the_hook_adds_the_marker_once_to_an_unmarked_info_and_keeps_other_extensions(tmp_path):
    meta = tmp_path / SHARD_DIR / "meta"
    meta.mkdir(parents=True)
    info_path = meta / "info.json"
    info_path.write_text(json.dumps({"isaac_capture_extensions": {"unavailable_fields_version": 1}, "fps": 30}))
    format_ = Human1MFormat()
    format_.write_attributes(tmp_path, {"synthetic_capture": True})
    once = info_path.read_bytes()
    format_.write_attributes(tmp_path, {"synthetic_capture": True})
    assert info_path.read_bytes() == once
    assert json.loads(once) == {
        "isaac_capture_extensions": {"unavailable_fields_version": 1, MOCK_KEY: True},
        "fps": 30,
    }
