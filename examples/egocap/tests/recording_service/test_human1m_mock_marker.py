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
    EGO,
    PICO,
    World,
    _coordinator,
    _record,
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
    """One Human-1M take whose generated sources are named before the stop, like the coordinator's handoff."""
    calibration, root = tmp_path / "cal", tmp_path / "out"
    _write_calibration(calibration)
    coordinator = _coordinator(root, calibration, monkeypatch)
    await coordinator.open()
    coordinator.set_task("wipe")
    episode = await coordinator.start_episode()
    service = coordinator._service
    if mock is not None:
        service.set_episode_mock_sources(episode.episode_id, mock)
    for sample in _samples(World()):
        service.submit_sample(episode.episode_id, sample)
    result = await coordinator.stop_episode(episode.episode_id)
    await coordinator.close()
    (path,) = root.rglob(".recording/episode_*.json")
    return result, read_manifest(path)


async def test_a_take_with_a_generated_source_is_flagged_and_its_manifest_says_so(tmp_path, monkeypatch):
    result, manifest = await _take(tmp_path, monkeypatch, {PICO})
    assert manifest.synthetic_capture is True
    assert result.qc_decision is QcDecision.FLAGGED_BAD


async def test_a_real_take_carries_no_mock_marker_in_its_shard(tmp_path, monkeypatch):
    result, manifest = await _take(tmp_path, monkeypatch, set())
    assert manifest.synthetic_capture is False
    assert MOCK_KEY not in json.dumps(_info(result.final_path))


async def test_the_shard_begins_before_the_flag_is_known_so_a_generated_take_is_not_marked_in_it(
    tmp_path, monkeypatch
):
    """Records the present behaviour: the manifest is None when the shard begins, so the begin-time marker is silent."""
    result, manifest = await _take(tmp_path, monkeypatch, {PICO})
    assert manifest.synthetic_capture is True
    if result.final_path is None or not (result.final_path / "meta" / "info.json").exists():
        # A flagged-bad take is kept out of the delivered tree; read its retained shard instead.
        (info_path,) = (tmp_path / "out").rglob("info.json")
    else:
        info_path = result.final_path / "meta" / "info.json"
    assert MOCK_KEY not in info_path.read_text()
