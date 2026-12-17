# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a Human-1M shard says about generated data, through the launcher's own path and the real writer.

The shard's mock marker is decided when the shard begins, from the take's manifest. A take's synthetic flag is
sealed only at the stop, so these tests record what actually reaches the delivered shard.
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
from recording_service import QcDecision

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


async def test_a_take_with_a_generated_source_says_so_in_its_manifest(tmp_path, monkeypatch):
    result, manifest = await _take(tmp_path, monkeypatch, {PICO})
    assert manifest.synthetic_capture is True
    # This station configures no capture checks, so the synthetic gate has nothing to join.
    assert result.qc_decision is QcDecision.SKIPPED


async def test_a_real_take_carries_no_mock_marker_in_its_shard(tmp_path, monkeypatch):
    result, manifest = await _take(tmp_path, monkeypatch, set())
    assert manifest.synthetic_capture is False
    assert MOCK_KEY not in json.dumps(_info(result.final_path))


async def test_the_shard_begins_before_the_flag_is_known_so_a_generated_take_is_not_marked_in_it(
    tmp_path, monkeypatch
):
    """Present behaviour: the manifest is None when the shard begins, so the begin-time marker is silent."""
    result, manifest = await _take(tmp_path, monkeypatch, {PICO})
    assert manifest.synthetic_capture is True
    info = result.final_path / "meta" / "info.json"
    assert info.exists()
    assert MOCK_KEY not in info.read_text()
