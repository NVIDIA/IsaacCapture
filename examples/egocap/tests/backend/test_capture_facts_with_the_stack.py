# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the recorder writes into a take about its capture, beside what the rest of the station does to a take.

A take carries each row's own sequence number from its source and the capture session's facts. Every take the
station can start carries them: the recording page's, a calibration tool's, and a take the capture checks set
apart. A label correction leaves them as they were, the take reader reads them back from a take in quarantine,
and upload sends them with the take, as files of the take like any other. Every take here is recorded through
the real coordinator and the real recording service (see qc_takes.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import zarr

from egocap.analytics.day_report import take_disposition
from egocap.recording.dataset_reader import EpisodeReader
from egocap.recording.episode_layout import manifest_path, read_manifest
from egocap_web.upload_plan import plan_batch, recorder_group_names, take_files, why_held
from recording_service import Disposition
from tests.backend.qc_takes import CAMERA_NAME, make_coordinator, offer, take_frames, tree
from tests.backend.test_day_report_with_takes_waiting import _new_batch, _page, _station, _studio, _task
from tests.backend.test_takes_left_behind_wire import _take

#: What the capture side says of its session, as the application hands it to the recorder when a take stops.
FACTS = {"session_id": "capture-1", "mode": 1, "unavailable": ["exposure_gain"]}
TRACKING = "pico_controller"


async def _recorded(coordinator, frames=None, **start):
    """Record one take through the coordinator to its result."""
    episode = await coordinator.start_episode("alex", **start)
    offer(coordinator, take_frames() if frames is None else frames)
    return await coordinator.stop_episode(episode.episode_id)


def _sequences(take: Path, source: str) -> list[int]:
    return zarr.open_group(str(take), mode="r")[source]["source_sequence"][:].tolist()


async def test_every_take_the_station_starts_carries_the_capture_facts_and_each_rows_sequence(tmp_path):
    root = tmp_path / "recordings"
    coordinator = make_coordinator(root, capture_facts=lambda: dict(FACTS), capture_is_synthetic=lambda: False)
    coordinator.set_task("pour water")
    try:
        page = await _recorded(coordinator)
        tool = await _recorded(coordinator, exempt_from_capture_checks=True, devices=frozenset({"headset"}))
        # Nothing tracked moves: the capture checks mark the take bad and set it apart.
        apart = await _recorded(coordinator, take_frames(frozen_head=True))
    finally:
        await coordinator.close(final=True)
    assert [page.disposition, tool.disposition, apart.disposition] == [
        Disposition.KEPT,
        Disposition.KEPT,
        Disposition.QUARANTINED,
    ]
    for take in (page.final_path, tool.final_path, apart.quarantine_path):
        said = dict(zarr.open_group(str(take), mode="r").attrs)["capture_session"]
        # The capture side's facts as they were handed over, and what this process counted on the way.
        assert {key: said[key] for key in FACTS} == FACTS and said["pipeline"]["ingress"]["offered"] > 0
        # Each camera frame and each tracking row keeps the number its source gave it, in the order it came.
        camera, tracking = _sequences(take, CAMERA_NAME), _sequences(take, TRACKING)
        assert camera and camera == sorted(set(camera)) and camera[0] == 0
        assert tracking and tracking == sorted(set(tracking)) and -1 not in tracking
    # The take's record is the one the stack reads: its version and its fields are as they were.
    session = root / page.session_id
    records = [read_manifest(manifest_path(session, index)) for index in range(3)]
    assert [record.synthetic_capture for record in records] == [False, False, False]
    assert [record.capture_checks_exempt for record in records] == [False, True, False]
    assert [
        take_disposition(root, take) for take in (page.final_path, tool.final_path, apart.quarantine_path)
    ] == [
        "kept",
        "kept",
        "quarantined",
    ]
    # The reader gives a take in quarantine back row by row, sequence included.
    reader = EpisodeReader(apart.quarantine_path)
    rows = list(reader.numeric_rows(TRACKING))
    assert [row.source_sequence for row in rows] == _sequences(apart.quarantine_path, TRACKING)


async def test_upload_sends_the_sequences_and_the_facts_as_files_of_the_take(tmp_path):
    root = tmp_path / "recordings"
    coordinator = make_coordinator(root, capture_facts=lambda: dict(FACTS), capture_is_synthetic=lambda: False)
    coordinator.set_task("pour water")
    try:
        kept = await _recorded(coordinator)
    finally:
        await coordinator.close(final=True)
    session = root / kept.session_id
    plan = plan_batch(root.resolve(), session)
    assert [take.episode_id for take in plan.takes] == [kept.episode_id] and why_held(kept.final_path) is None
    names = {name for name, _path in take_files(kept.final_path)}
    # The facts are in the take's own metadata, and each source's sequences are an array of the take.
    assert "zarr.json" in names
    assert any(name.startswith(f"{CAMERA_NAME}/source_sequence/") for name in names)
    assert any(name.startswith(f"{TRACKING}/source_sequence/") for name in names)
    assert "capture_session" in json.loads((kept.final_path / "zarr.json").read_text())["attributes"]
    # Nothing new stands beside the takes: what describes them all is what it was.
    assert recorder_group_names(session) >= {"config.yaml"}
    assert sorted(path.name for path in session.iterdir() if path.is_file()) == ["config.yaml"]


async def test_a_label_correction_leaves_the_capture_facts_and_the_sequences_of_a_take_as_they_were(tmp_path):
    root = tmp_path / "out"
    context = await _station(root)
    try:
        kept = (await _take(context))["last_result"]
        await _new_batch(context)
        take = root / kept["location"]
        session = kept["location"].split("/")[0]
        before = tree(take)
        facts = json.loads((take / "zarr.json").read_text())["attributes"]["capture_session"]
        sequences = _sequences(take, CAMERA_NAME)
        client = _page(root, context)
        assert _task(client, session=session, episodes="0", task="Wash the cup.").status_code == 200
        assert _studio(client, session=session, studio="Pantry").status_code == 200
        attributes = json.loads((take / "zarr.json").read_text())["attributes"]
        assert attributes["task_description"] == "Wash the cup."
        # The correction rewrites the take's labels and nothing else of it.
        assert attributes["capture_session"] == facts and _sequences(take, CAMERA_NAME) == sequences
        after = tree(take)
        assert sorted(name for name in after if after[name] != before[name]) == ["zarr.json"]
    finally:
        await context.coordinator.close(final=True)
