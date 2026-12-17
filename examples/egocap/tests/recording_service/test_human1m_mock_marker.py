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
from synthetic import take_samples  # noqa: F401 -- keeps the helper module on the path like its siblings
from test_human1m_live_end_to_end import (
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
