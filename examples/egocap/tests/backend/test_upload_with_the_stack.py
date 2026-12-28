# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Upload beside what the rest of the station does to a session.

A session of a station with gloves, rectification and calibration tools holds more than takes: the files the
recorder preserved beside them. What upload sends of them is what the recorder's own record names, and never a
folder of corrected copies. A label correction holds a session with the recorder's lock and no beat: upload does
not read that session as ended meanwhile. A calibration tool's take is marked with what the capture side said,
like the page's. And a take that is asked for, and waits on the gloves, holds upload as it holds the corrected
copy, by one answer of the application.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

from capture_server.protocol import SourceType
from egocap.analytics.day_report import take_disposition
from egocap.calibration.files import (
    HEAD_INTRINSICS,
    HEAD_LENS_INTRINSICS,
    WRIST_OFFSETS,
)
from egocap.calibration.rectification_files import RECORD_NAME
from egocap.recording.episode_layout import manifest_path, read_manifest, write_manifest
from egocap_web import app as app_module
from egocap_web.auto_align import AutoAligner
from egocap_web.glove_pairs import ARCHIVE_NAMES
from egocap_web.rectified_copy import TAKE_STARTING
from egocap_web.upload_plan import (
    CALIBRATION,
    LINKED,
    MOCK,
    EndedBatches,
    group_files,
    plan_batch,
    recorder_group_names,
    session_paths,
    take_files,
    why_held,
)
from recording_service import (
    CalibrationAsset,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    OutputScan,
    QcConfig,
    RecordingService,
    ServiceConfig,
)
from tests.backend.qc_takes import make_coordinator, offer, take_frames
from tests.backend.test_auto_align import INDEX, _result
from tests.backend.upload_fakes import FOLDERS, Station
from tests.recording.unit.test_align_kept_episode import build_raw, make_manifest, timing_under

#: What a session of the whole station is given beside its takes: the station's calibration files (one with the
#: statement of how it came to be), the run's record of its correction and the lens it was built from, the
#: wrist offsets, and the operator's glove pair.
PRESERVED = (
    HEAD_INTRINSICS,
    HEAD_LENS_INTRINSICS,
    RECORD_NAME,
    WRIST_OFFSETS,
    ARCHIVE_NAMES["left"],
    ARCHIVE_NAMES["right"],
)
#: A file the session names and was not given: the station had none when the session opened.
ABSENT = "head_camera_extrinsics.json"


def _assets(directory: Path) -> tuple[CalibrationAsset, ...]:
    """The files of ``PRESERVED`` in a station's folder, and one the station does not hold."""
    directory.mkdir()
    for name in PRESERVED:
        content = {"schema_version": 1, "provenance": {"producer": {"software": "egocap"}}}
        (directory / name).write_text(json.dumps(content))
    held = tuple(CalibrationAsset(name=name, path=directory / name, required=True) for name in PRESERVED)
    return (*held, CalibrationAsset(name=ABSENT, path=directory / ABSENT, required=False))


async def _recorded(root: Path, assets: tuple[CalibrationAsset, ...]) -> Path:
    """A closed session of one kept take, recorded by the real service with the given files."""
    config = ServiceConfig(
        output_root=root,
        numeric_sources=(NumericSourceSpec("tracker", (FieldSpec("v", "float64"),), "PicoTrackingFrame"),),
        qc=QcConfig(required_sources=("tracker",)),
        calibration_assets=assets,
        station_label="Bench A",
    )
    service = RecordingService(config)
    session = await service.open_session()
    episode = await service.start_episode("Pour water.", "alex")
    for index in range(5):
        service.submit_sample(episode.episode_id, NumericSample("tracker", float(index), float(index), {"v": 1.0}))
    await service.stop_episode(episode.episode_id)
    await service.close()
    return root / session.session_id


# --- what upload sends of a session, and what stays on the station ----------------------------------------------


async def test_upload_names_every_file_the_recorder_preserved_in_a_session_and_none_it_did_not(tmp_path):
    root = tmp_path / "recordings"
    session = await _recorded(root, _assets(tmp_path / "station"))
    names = recorder_group_names(session)
    # The dataset's own two files, and each file the recorder's record says it preserved: the calibration with
    # its statement of how it came to be, the correction's record and its lens, the wrist offsets, the glove pair.
    assert names == frozenset({"zarr.json", "config.yaml", *PRESERVED})
    assert ABSENT not in names
    # Sent are the named files that are there: this session, which is not routed, has no metadata of its own.
    sent = sorted({"config.yaml", *PRESERVED})
    assert [name for name, _path in group_files(session, names)] == sent
    # Anything else beside the takes is nobody's to send: a note, a lock, the recorder's own records.
    (session / "notes.txt").write_text("left by hand")
    assert [name for name, _path in group_files(session, recorder_group_names(session))] == sent


async def test_a_folder_of_corrected_copies_and_the_quarantine_folder_are_no_batch_to_upload(tmp_path):
    root = tmp_path / "recordings"
    session = await _recorded(root, ())
    # A corrected copy of the take, as the rectify tool leaves one beside the session, and a quarantine folder.
    copy = root / f"{session.name}_rectified" / "episode_0"
    copy.mkdir(parents=True)
    (copy / "head_camera.mp4").write_bytes(b"video")
    (copy / RECORD_NAME).write_text("{}")
    (root / "_quarantine" / session.name).mkdir(parents=True)
    assert session_paths(root) == [session]
    plan = plan_batch(root.resolve(), session)
    # The plan holds the recorded take alone, by its record: nothing of the copies' folder is in it.
    assert [take.location for take in plan.takes] == [f"{session.name}/episode_0"]
    assert not any("_rectified" in str(take.directory) for take in plan.takes)


# --- a session a label correction holds is not ended ------------------------------------------------------------


async def test_a_session_a_correction_holds_is_not_read_as_ended_and_is_once_it_is_let_go(tmp_path):
    root = tmp_path / "recordings"
    session = await _recorded(root, ())
    ended = EndedBatches(watch_seconds=0.0)
    assert ended.ended(session, None) == (True, 0.0)
    # A correction holds the session with the recorder's own lock and writes no beat.
    with OutputScan(watch_seconds=0.0).held_closed(session):
        assert ended.ended(session, None) == (False, 0.0)
    assert ended.ended(session, None) == (True, 0.0)


# --- a tool's take is marked like the page's --------------------------------------------------------------------


async def test_a_calibration_tools_take_is_marked_by_its_generated_sources_and_read_by_every_reader(tmp_path):
    root = tmp_path / "recordings"
    coordinator = make_coordinator(root)
    coordinator.set_task("Calibration: head camera")
    asked: list[tuple[str, object]] = []

    async def before_take(operator, devices) -> None:
        asked.append((operator, devices))

    coordinator.before_take = before_take
    try:
        # A tool's take: exempt from the capture checks, recorded with the devices its tool uses, from a headset
        # whose descriptor declares it generated.
        tool = await coordinator.start_episode(
            "alex", exempt_from_capture_checks=True, devices=frozenset({"headset"})
        )
        offer(coordinator, take_frames(mock_sources=(SourceType.HEAD,)))
        await coordinator.stop_episode(tool.episode_id)
        # The next take's descriptor declares nothing generated.
        page = await coordinator.start_episode("alex")
        offer(coordinator, take_frames())
        await coordinator.stop_episode(page.episode_id)
    finally:
        await coordinator.close(final=True)
    assert asked == [("alex", frozenset({"headset"})), ("alex", None)]
    session = root / tool.episode_id.split("/")[0]
    first, second = read_manifest(manifest_path(session, 0)), read_manifest(manifest_path(session, 1))
    assert (first.synthetic_capture, first.capture_checks_exempt) == (True, True)
    assert (second.synthetic_capture, second.capture_checks_exempt) == (False, False)
    # The record's new field changes nothing for who reads what became of a take.
    assert take_disposition(root, session / "episode_0") == "kept"
    assert take_disposition(root, session / "episode_1") == "kept"
    # Neither a practice take nor a calibration take is uploaded; the practice take is said to be one first.
    plan = plan_batch(root.resolve(), session)
    assert plan.skipped == {tool.episode_id: MOCK}
    assert [take.episode_id for take in plan.takes] == [page.episode_id]
    assert CALIBRATION != MOCK


# --- one answer for a take that is coming -----------------------------------------------------------------------


def _wait(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.02)


def test_a_take_that_was_asked_for_holds_the_uploader_and_the_corrected_copy_by_one_answer(
    monkeypatch, unused_tcp_port, tmp_path
):
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "1")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    copy = {
        "take": "session_a/episode_0",
        "cameras": {"head_camera": "ego"},
        "geometry": {"output_size_wh": [64, 48]},
    }
    with TestClient(app_module.app) as client:
        state = client.app.state
        coordinator, upload = state.recording_context.coordinator, state.upload
        auth = {"X-Control-Token": state.recording_context.control_token}
        _wait(lambda: upload._recording is False)
        # A take was asked for and its start is not answered: the gloves are being looked up, say. Nothing of
        # the recorder says a take is being written yet.
        coordinator._takes_asked += 1
        assert state.calibration.take_in_progress() is None
        _wait(lambda: upload._recording is True)
        waiting = client.post("/api/calibration/rectification/copy", json=copy, headers=auth)
        assert (waiting.status_code, waiting.json()) == (409, {"detail": TAKE_STARTING})
        # The take was refused or held: both go on.
        coordinator._takes_asked -= 1
        _wait(lambda: upload._recording is False)
        answered = client.post("/api/calibration/rectification/copy", json=copy, headers=auth)
        assert answered.status_code == 404
        # A take being written holds both as it always did.
        monkeypatch.setattr(state.calibration, "take_in_progress", lambda: "finish the take being recorded first")
        _wait(lambda: upload._recording is True)
        written = client.post("/api/calibration/rectification/copy", json=copy, headers=auth)
        assert (written.status_code, written.json()) == (409, {"detail": "finish the take being recorded first"})


# --- a take the station time-aligned ----------------------------------------------------------------------------


async def _aligned_by_the_real_aligner(root: Path) -> tuple[Path, Path]:
    """A kept take and the copy the real time aligner made of it: the take's session, and the copy."""
    session = root / "s1"
    build_raw(session, timing=timing_under(0.02))
    write_manifest(session, make_manifest(session, session_id="s1"))
    aligner = AutoAligner(root, INDEX)
    aligner.submit(_result(index=0, session_id="s1", final_path=session / "episode_0"))
    await aligner.close(asyncio.create_task(aligner.run()), 120)
    copy = root / "s1_aligned" / "episode_0"
    assert copy.is_dir()
    return session, copy


async def test_a_take_the_station_time_aligned_is_uploaded_with_its_copy_although_their_videos_share_a_file(
    tmp_path, stand_in
):
    station = Station(tmp_path, stand_in)
    session, copy = await _aligned_by_the_real_aligner(station.out)
    take = session / "episode_0"
    # The aligner does not copy the videos, it links them: each has two names, the take's and the copy's.
    videos = sorted(path.name for path in take.iterdir() if path.suffix == ".mp4")
    assert videos and all(os.lstat(take / name).st_nlink == 2 for name in videos)
    assert all(os.path.samefile(take / name, copy / name) for name in videos)
    assert (why_held(take), why_held(copy)) == (None, None)
    assert {name for name, _path in take_files(take)} >= set(videos)
    assert {name for name, _path in take_files(copy)} >= set(videos)
    station.set_up()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    sent = station.sent()
    for name in videos:
        # Filed under the folder of the task the recorder was given ("episode task").
        assert f"{FOLDERS['kept_folder']}/episode_task-ac0edb19/s1/episode_0/{name}" in sent
        assert f"{FOLDERS['aligned_folder']}/episode_task-ac0edb19/s1/episode_0/{name}" in sent
    assert station.service.take_states("s1")["e0"]["state"] == "uploaded"


async def test_a_second_name_is_the_aligners_only_between_a_take_and_its_own_copy(tmp_path):
    session, copy = await _aligned_by_the_real_aligner(tmp_path / "recordings")
    take = session / "episode_0"
    video = sorted(path.name for path in take.iterdir() if path.suffix == ".mp4")[0]
    # A third name, anywhere: the file is no longer the take's and its copy's alone, and both are held.
    os.link(take / video, tmp_path / "taken-out.mp4")
    assert (why_held(take), why_held(copy)) == (LINKED, LINKED)
    assert video not in {name for name, _path in take_files(take)}
    (tmp_path / "taken-out.mp4").unlink()
    assert (why_held(take), why_held(copy)) == (None, None)
    # Two names of which the second is not in the copy: another file's content put in the take.
    (copy / video).unlink()
    os.link(take / video, tmp_path / "elsewhere.mp4")
    assert why_held(take) == LINKED
    # A file of its own at the copy's place does not make the take's second name the copy's.
    (copy / video).write_bytes(b"another file")
    assert why_held(take) == LINKED
    # Neither does a link standing there, though it leads to the very file.
    (copy / video).unlink()
    (copy / video).symlink_to(take / video)
    assert why_held(take) == LINKED
    # Deeper in a take the aligner links nothing: a second name there is never its own.
    (tmp_path / "elsewhere.mp4").unlink()
    (copy / video).unlink()
    os.link(take / video, copy / video)
    assert why_held(take) is None
    nested = next(path for path in take.iterdir() if path.is_dir())
    inner = next(path for path in nested.rglob("*") if path.is_file())
    twin = copy / inner.relative_to(take)
    twin.parent.mkdir(parents=True, exist_ok=True)
    twin.unlink(missing_ok=True)
    os.link(inner, twin)
    assert why_held(take) == LINKED


async def test_a_second_name_reached_through_a_linked_copy_folder_or_take_directory_is_not_the_aligners(tmp_path):
    session, copy = await _aligned_by_the_real_aligner(tmp_path / "recordings")
    take = session / "episode_0"
    # A file from outside the recordings, given a name in the take: two names, its own place and the take.
    outside = tmp_path / "elsewhere" / "episode_0"
    outside.mkdir(parents=True)
    (outside / "private.bin").write_bytes(b"not a recording")
    os.link(outside / "private.bin", take / "private.bin")
    assert why_held(take) == LINKED
    # The take's directory in the copy made a link to the outside file's directory: the twin's place then
    # resolves to the outside file itself, which is the same file and no link, and must still not pass.
    kept_aside = copy.with_name("episode_0.kept-aside")
    copy.rename(kept_aside)
    copy.symlink_to(outside, target_is_directory=True)
    assert os.path.samefile(copy / "private.bin", take / "private.bin")
    assert why_held(take) == LINKED
    assert "private.bin" not in {name for name, _path in take_files(take)}
    copy.unlink()
    kept_aside.rename(copy)
    # The copy's folder itself made a link to a place elsewhere that holds the same directory and file.
    aligned = copy.parent
    aligned_aside = aligned.with_name("s1_aligned.kept-aside")
    aligned.rename(aligned_aside)
    aligned.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    assert os.path.samefile(aligned / "episode_0" / "private.bin", take / "private.bin")
    assert why_held(take) == LINKED
    # Put back as the aligner left it, and without the outside file, the take is the aligner's again.
    aligned.unlink()
    aligned_aside.rename(aligned)
    (take / "private.bin").unlink()
    assert (why_held(take), why_held(copy)) == (None, None)
