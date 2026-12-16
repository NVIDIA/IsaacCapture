# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Looking through a kept take without HTTP: the listing a take is chosen from, what a take holds, and the
views of one frame, on synthetic takes whose frames carry their own number. The lenses are synthetic, the
plans are the library's, and a take recorded corrected is given the record a corrected run leaves."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import zarr

from egocap.calibration.files import (
    HEAD_INTRINSICS,
    HEAD_LENS_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    intrinsics_from_record,
)
from egocap.calibration.rectification_files import RECORD_NAME, RECORD_UNREADABLE, TAKE_OUTSIDE_SESSION
from egocap.calibration.rectify import OutputGeometry, plan_rectification
from egocap.calibration.rectify_take import CameraRectification, plan_for_video, rectify_episode
from egocap.calibration.take import CalibrationTake
from egocap_web import take_inspection
from egocap_web.calibration_common import CalibrationRefusal
from egocap_web.recordings import BROWSING_OFF
from egocap_web.rectification_service import planned
from egocap_web.take_inspection import (
    AS_RECEIVED,
    LENS_UNREADABLE,
    LENS_VIEW_NOT_KEPT,
    NO_ROLE,
    NOT_A_FOLDER,
    NOT_THE_STATIONS,
    RECORDED_CORRECTED,
    TAKE_UNREADABLE,
    UNKNOWN,
    TakeInspection,
    parse_frame_request,
    take_listing,
)
from tests.backend.kept_takes import (
    FPS,
    HEAD,
    WRIST,
    TakeHostDouble,
    freeze,
    number_of,
    numbered,
    snapshot,
    write_kept_take,
)
from tests.recording.unit.calibration_rectify_helpers import SIZE, camera_matrix, good_intrinsics, good_record

TAKE = "session_a/episode_0"
FRAMES = 90
LOGGER = "isaaccapture.egocap.take_inspection"
#: The stored framing a page asks to see: half the camera's picture, only where the camera supplies every pixel.
STORED = {"output_size_wh": [320, 240], "balance": 0.0, "fov_scale": 1.0, "allow_border": False, "K": None}
ASK = {"take": TAKE, "camera": HEAD, "role": "ego", "frame": 0, "geometry": STORED, "max_side": 640}
LENS_WORDS = f"{HEAD_INTRINSICS} (pinhole lens model, error 0.21 px, calibrated 2026-03-04 10:20)"


def picture_of(view: dict) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(view["jpeg"]), dtype=np.uint8), cv2.IMREAD_COLOR)


def outline(shown: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """Where a picture that was sent is the outline's green and the same picture with nothing drawn is not."""
    differs = np.abs(shown.astype(int) - plain.astype(int)).sum(axis=2) > 150
    return differs & (shown[..., 1] > 170) & (shown[..., 0] < 120) & (shown[..., 2] < 120)


def recorded_frame(episode: Path, camera: str, index: int) -> np.ndarray:
    """One frame of a take's video as a decoder gives it, with nothing between it and the test."""
    video = cv2.VideoCapture(str(episode / f"{camera}.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, index)
    decoded, frame = video.read()
    video.release()
    assert decoded
    return frame


@pytest.fixture(autouse=True)
def recordings_may_be_browsed(monkeypatch):
    # The take tools are held to the recordings browser's switch; a test of the switch sets it for itself.
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "1")


@pytest.fixture(scope="module")
def encoded_take(tmp_path_factory) -> Path:
    """The kept take every test starts from, encoded once; each test works on a copy of its own."""
    made = tmp_path_factory.mktemp("encoded") / "recordings"
    write_kept_take(made / TAKE, {HEAD: FRAMES, WRIST: 5})
    return made


@pytest.fixture
def output(tmp_path, encoded_take) -> Path:
    """A recording output with one kept take of two cameras, whose session froze the head camera's lens."""
    made = tmp_path / "recordings"
    shutil.copytree(encoded_take, made)
    freeze(made / "session_a", HEAD_INTRINSICS, good_record(camera=HEAD))
    return made


@pytest.fixture
def host(tmp_path, output) -> TakeHostDouble:
    return TakeHostDouble(tmp_path / "calibration", output)


@pytest.fixture
async def tool(host, output):
    made = TakeInspection(host=host, output_root=output, run=planned)
    yield made
    await made.aclose()


def corrected_session(output: Path, name: str = "session_c", **changes) -> str:
    """A kept take whose head camera was recorded already corrected, as such a run leaves its session: the
    record of the correction, the corrected camera under the role's name and the lens under its lens name."""
    lens = good_record(camera=HEAD)
    plan = plan_rectification(intrinsics_from_record(lens, HEAD_INTRINSICS), SIZE, OutputGeometry(SIZE))
    applied = {**plan.metadata(calibration_file=HEAD_INTRINSICS, calibration_sha256="0" * 64), **changes}
    session = output / name
    write_kept_take(session / "episode_0", {HEAD: 6})
    freeze(session, RECORD_NAME, {"version": 1, "cameras": {HEAD: applied}})
    freeze(session, HEAD_INTRINSICS, applied)
    freeze(session, HEAD_LENS_INTRINSICS, lens)
    return f"{name}/episode_0"


async def refused(work, status: int, detail: str | None = None) -> CalibrationRefusal:
    with pytest.raises(CalibrationRefusal) as caught:
        await work
    assert caught.value.status == status, caught.value.detail
    if detail is not None:
        assert caught.value.detail == detail
    return caught.value


class Decoders:
    """Every decoder opened while this stands in for OpenCV's, with what was asked of each."""

    def __init__(self, monkeypatch, seeks_to: int | None = None, lost: bool = False) -> None:
        self.opened: list[str] = []
        self.released = 0
        self.seeks: list[int] = []
        real = cv2.VideoCapture
        decoders = self

        class Decoder:
            def __init__(self, path):
                decoders.opened.append(Path(path).name)
                self._real = real(path)
                self._lost = False

            def set(self, prop, value):
                decoders.seeks.append(int(value))
                # A decoder that only lands on every so-manyth frame, or that cannot say where it landed.
                self._lost = lost
                target = int(value) if seeks_to is None else int(value) - int(value) % seeks_to
                return self._real.set(prop, target)

            def get(self, prop):
                if self._lost and prop == cv2.CAP_PROP_POS_FRAMES:
                    return -1
                return self._real.get(prop)

            def release(self):
                decoders.released += 1
                self._real.release()

            def __getattr__(self, name):
                return getattr(self._real, name)

        monkeypatch.setattr(cv2, "VideoCapture", Decoder)


# --- a station that left the recordings browser switched off ---------------------------------------------------


@pytest.mark.parametrize("switch", [None, "0"])
async def test_nothing_is_listed_described_or_shown_on_a_station_whose_recordings_may_not_be_browsed(
    tool, host, monkeypatch, switch
):
    decoders = Decoders(monkeypatch)
    if switch is None:
        monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED")
    else:
        monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", switch)
    asked = []
    monkeypatch.setattr(
        take_inspection.recordings, "directory_listing", lambda *arguments: asked.append(arguments)
    )
    for call in (tool.takes(""), tool.takes("session_a"), tool.describe(TAKE), tool.frame(ASK)):
        await refused(call, 403, BROWSING_OFF)
    # Told before the request is read, so one that is malformed is told the same and nothing more.
    for call in (tool.takes(None), tool.describe(None), tool.frame({"take": None})):
        await refused(call, 403, BROWSING_OFF)
    # The disk was not asked: no listing, no take resolved, no role read, no decoder opened, nothing kept open.
    assert asked == [] and host.resolved == [] and host.refreshed == 0
    assert decoders.opened == [] and tool._video is None and tool._idle is None


async def test_switching_the_recordings_browser_on_is_all_it_takes(tool, monkeypatch):
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "0")
    await refused(tool.frame(ASK), 403, BROWSING_OFF)
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "true")
    assert (await tool.takes(""))["entries"][0]["name"] == "session_a"
    assert (await tool.describe(TAKE))["take"] == TAKE and (await tool.frame(ASK))["frame"] == 0


# --- the listing a take is chosen from --------------------------------------------------------------------------


async def test_the_listing_shows_the_folders_of_the_recording_output_and_marks_the_kept_takes(tool, output):
    session = output / "session_a"
    (session / "episode_1.pending").mkdir()
    (session / "episode_2").mkdir()
    (session / ".recording").mkdir()
    (output / "session_a_aligned" / "episode_0").mkdir(parents=True)
    (output / "session_a_rectified" / "episode_0").mkdir(parents=True)
    (output / "station_status").mkdir()
    (output / "notes.txt").write_text("not a folder")

    top = await tool.takes("")
    # Folders only, with the copies made from a recording left out: they are not takes to look through.
    assert top["path"] == "" and [(entry["name"], entry["take"]) for entry in top["entries"]] == [
        ("session_a", False),
        ("station_status", False),
    ]
    inside = await tool.takes("session_a")
    # A take being written and the recorder's own folder are hidden, and a folder named like a take that the
    # recorder never finished is not one.
    assert inside["path"] == "session_a"
    assert [(entry["name"], entry["take"]) for entry in inside["entries"]] == [
        ("episode_0", True),
        ("episode_2", False),
    ]
    assert all(isinstance(entry["mtime"], float) for entry in inside["entries"])
    assert sorted(inside["entries"][0]) == ["mtime", "name", "outcome", "take"]


@pytest.mark.parametrize("damaged", [b"\xff\xfe\x00 not text", b"[1, 2]", b'{"attributes": 7}'])
async def test_one_take_whose_metadata_is_damaged_does_not_cost_its_session_the_listing(tool, output, damaged):
    session = output / "session_a"
    (session / "episode_3").mkdir()
    (session / "episode_3" / "zarr.json").write_bytes(damaged)
    inside = await tool.takes("session_a")
    # The listing answers, and the take beside the damaged one is still one to look through. The damaged
    # folder is listed like any folder named as a take that no record owns.
    assert [(entry["name"], entry["take"]) for entry in inside["entries"]] == [
        ("episode_0", True),
        ("episode_3", True),
    ]


async def test_the_listing_is_the_recordings_browsers_own(tool, output, monkeypatch):
    asked = []

    def listing(base, path):
        asked.append((base, path))
        return {"path": path, "entries": [{"name": "episode_0", "is_dir": True, "size": None, "mtime": 1.0}]}

    monkeypatch.setattr(take_inspection.recordings, "directory_listing", listing)
    listed = await tool.takes("session_a")
    assert asked == [(output.resolve(), "session_a")]
    # A take no record of a session owns is told by its directory, and nothing says what became of it.
    entry = {"name": "episode_0", "take": True, "outcome": None, "mtime": 1.0}
    assert listed == {"path": "session_a", "entries": [entry]}


async def test_a_recording_output_that_does_not_exist_yet_lists_nothing(host, tmp_path):
    empty = TakeInspection(host=host, output_root=tmp_path / "not-recorded-yet", run=planned)
    assert await empty.takes("") == {"path": "", "entries": []}
    await empty.aclose()


@pytest.mark.parametrize("path", ["nowhere", "..", "../..", "session_a/episode_0/head_camera.mp4", ".hidden"])
async def test_a_path_that_leads_to_no_folder_of_the_recording_output_is_not_found(tool, output, path):
    (output / ".hidden").mkdir()
    await refused(tool.takes(path), 404, NOT_A_FOLDER)


@pytest.mark.parametrize("path", [None, 3, "a\x00b", "x" * 1025])
async def test_a_path_that_is_no_path_is_refused_before_the_disk_is_asked(tool, path):
    await refused(tool.takes(path), 400, "path must be a folder under the recording output")


async def test_a_path_the_filesystem_will_not_look_up_is_not_found(tool):
    await refused(tool.takes("half\ud800"), 404, NOT_A_FOLDER)
    assert "/" not in NOT_A_FOLDER and take_listing.__doc__


# --- what a take holds ------------------------------------------------------------------------------------------


async def test_a_take_is_described_by_its_cameras_and_the_calibration_its_own_session_froze(tool, host, output):
    described = await tool.describe(TAKE)
    assert host.refreshed == 1 and described["take"] == TAKE
    assert described["cameras"] == [
        {
            "camera": HEAD,
            "frames": FRAMES,
            "duration_s": pytest.approx((FRAMES - 1) / FPS),
            "recorded": AS_RECEIVED,
            "recorded_note": None,
            # The session's file is stamped for this camera, which is what tells whose it is.
            "role": "ego",
            "role_told_by": "take",
        },
        {
            "camera": WRIST,
            "frames": 5,
            "duration_s": pytest.approx(4 / FPS),
            "recorded": AS_RECEIVED,
            "recorded_note": None,
            # Nothing in the session names this camera: the station's roles as they are now stand in.
            "role": "wrist_left",
            "role_told_by": "station",
        },
    ]
    assert described["lenses"] == {
        "ego": {
            "file": HEAD_INTRINSICS,
            "model": "pinhole",
            "rms_px": 0.21,
            "calibrated_at": "2026-03-04T10:20:30+00:00",
            "camera": HEAD,
        },
        "wrist_left": None,
        "wrist_right": None,
    }
    assert described["copy"] == {"name": "session_a_rectified/episode_0", "exists": False, "problem": None}
    assert str(output) not in json.dumps(described)


async def test_a_cameras_role_is_the_one_its_session_recorded_and_not_the_one_the_station_gives_it_today(
    tool, host, output
):
    # Recorded while the wrist camera was the right wrist, with session files that name no camera; since then
    # the station gave that camera the left wrist. The session's own record is asked before the station.
    (output / "session_a" / "camera_roles.json").write_text(
        json.dumps({"version": 1, "camera_roles": {"ego": HEAD, "wrist_left": None, "wrist_right": WRIST}})
    )
    freeze(
        output / "session_a",
        HEAD_INTRINSICS,
        {key: value for key, value in good_record().items() if key != "camera"},
    )
    assert host.roles["wrist_left"] == WRIST
    described = await tool.describe(TAKE)
    roles = {row["camera"]: (row["role"], row["role_told_by"]) for row in described["cameras"]}
    assert roles == {HEAD: ("ego", "take"), WRIST: ("wrist_right", "take")}
    # A session file stamped for a camera still tells first: the record is asked only where no file names it.
    freeze(output / "session_a", "left_wrist_camera_intrinsics.json", good_record(camera=WRIST))
    again = await tool.describe(TAKE)
    assert {row["camera"]: row["role"] for row in again["cameras"]}[WRIST] == "wrist_left"
    # A camera the record does not name falls back on the station's roles of today.
    (output / "session_a" / "left_wrist_camera_intrinsics.json").unlink()
    (output / "session_a" / "camera_roles.json").write_text(
        json.dumps({"version": 1, "camera_roles": {"ego": HEAD, "wrist_left": None, "wrist_right": None}})
    )
    last = await tool.describe(TAKE)
    assert {row["camera"]: (row["role"], row["role_told_by"]) for row in last["cameras"]}[WRIST] == (
        "wrist_left",
        "station",
    )


async def test_a_camera_nothing_tells_the_role_of_has_none_and_a_copy_that_exists_is_said(tool, host, output):
    host.roles = {"ego": None, "wrist_left": None, "wrist_right": None}
    (output / "session_a" / HEAD_INTRINSICS).write_text("{ not json")
    rectified = output / "session_a_rectified" / "episode_0"
    rectified.mkdir(parents=True)
    described = await tool.describe(TAKE)
    assert [(row["role"], row["role_told_by"]) for row in described["cameras"]] == [(None, None), (None, None)]
    # A file that stands there and cannot be read is named, with nothing else known of it.
    assert described["lenses"]["ego"] == {
        "file": HEAD_INTRINSICS,
        "model": None,
        "rms_px": None,
        "calibrated_at": None,
        "camera": None,
        # Said, so that the page does not offer it as the calibration a copy would be made with.
        "problem": LENS_UNREADABLE,
    }
    assert described["copy"] == {"name": "session_a_rectified/episode_0", "exists": True, "problem": None}


async def test_a_take_recorded_corrected_or_that_cannot_say_is_described_as_such(tool, output):
    corrected = await tool.describe(corrected_session(output))
    row = corrected["cameras"][0]
    # A corrected video needs no lens to be shown, so no role is asked for it.
    assert (row["recorded"], row["recorded_note"], row["role"], row["role_told_by"]) == (
        RECORDED_CORRECTED,
        None,
        None,
        None,
    )
    assert corrected["lenses"]["ego"]["file"] == HEAD_LENS_INTRINSICS
    (output / "session_c" / RECORD_NAME).write_text("{ not json")
    unknown = (await tool.describe("session_c/episode_0"))["cameras"][0]
    assert (unknown["recorded"], unknown["recorded_note"], unknown["role"]) == (UNKNOWN, RECORD_UNREADABLE, None)


@pytest.mark.parametrize("take", [None, "", "   ", 7])
async def test_a_take_that_is_not_named_is_refused(tool, take):
    await refused(tool.describe(take), 400, "take must be a path under the recording output")


async def test_a_take_that_cannot_be_opened_is_refused_in_words(tool, output, monkeypatch, caplog):
    await refused(tool.describe("session_a/episode_9"), 404, "that is not a recorded take")
    broken = output / "session_b" / "episode_0"
    broken.mkdir(parents=True)
    (broken / "zarr.json").write_text("{ not a group")
    await refused(
        tool.describe("session_b/episode_0"), 409, "the take could not be opened: it is not a recorded episode"
    )
    await refused(tool.frame({**ASK, "take": "session_b/episode_0"}), 409)

    def trips(episode):
        raise KeyError(f"no such array under {episode}")

    monkeypatch.setattr(take_inspection, "CalibrationTake", trips)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        await refused(tool.describe(TAKE), 409, TAKE_UNREADABLE)
        await refused(tool.frame(ASK), 409, TAKE_UNREADABLE)
    # The cause is in the log, with the directory the page is never shown.
    assert "A take could not be opened to describe" in caplog.text
    assert "A take could not be opened to look through" in caplog.text


# --- one frame, of a take recorded as received -------------------------------------------------------------------


async def test_a_video_with_another_number_of_frames_than_the_take_recorded_is_shown_with_a_warning(tool, output):
    # The wrist video, written again two frames short of the five rows of its times.
    short = cv2.VideoWriter(str(output / TAKE / f"{WRIST}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    for _ in range(3):
        short.write(np.zeros((SIZE[1], SIZE[0], 3), np.uint8))
    short.release()
    ask = {**ASK, "camera": WRIST, "role": None}
    plain = "Shown as recorded only: which of the station's cameras this video is from is not known."
    warned = (
        f"{plain} The video declares 3 frames and the take recorded 5, so a picture may be shown with another "
        "frame's time."
    )
    # With every frame, and the frame is still shown.
    for index in (0, 2):
        reply = await tool.frame({**ask, "frame": index})
        assert reply["headline"] == warned and reply["views"]["recorded"]["jpeg"]
    # A video whose count agrees, and one whose container states none, carry no such sentence.
    assert (await tool.frame(ASK))["headline"].endswith(f"{LENS_WORDS}.")
    assert take_inspection._count_problem(0, 5) is None


async def test_a_frame_recorded_as_received_is_shown_three_ways_with_the_takes_own_calibration(tool, host, output):
    # The station has solved the head camera again since: its file must take no part.
    freeze(host.directory, HEAD_INTRINSICS, good_record(K=camera_matrix(505.0, 318.0, 242.0).tolist()))
    before = snapshot(output / "session_a")
    reply = await tool.frame({**ASK, "frame": 7})

    assert (reply["take"], reply["camera"], reply["role"]) == (TAKE, HEAD, "ego")
    assert (reply["frame"], reply["frames"], reply["fps"]) == (7, FRAMES, pytest.approx(FPS))
    assert reply["time_s"] == pytest.approx(7 / FPS) and reply["duration_s"] == pytest.approx((FRAMES - 1) / FPS)
    assert reply["recorded"] == AS_RECEIVED
    assert reply["headline"] == f"Corrected with the calibration frozen in this take's session: {LENS_WORDS}."
    assert reply["calibration"] == {
        "file": HEAD_INTRINSICS,
        "model": "pinhole",
        "rms_px": 0.21,
        "calibrated_at": "2026-03-04T10:20:30+00:00",
        "camera": HEAD,
    }
    views = reply["views"]
    # In the order the views are always shown.
    assert list(views) == ["recorded", "corrected", "stored"]

    # As recorded: the frame asked for, at its own size.
    recorded = picture_of(views["recorded"])
    assert views["recorded"]["size_wh"] == [640, 480] and recorded.shape == (480, 640, 3)
    assert number_of(recorded) == 7

    # The stored framing: the frame through the plan a copy of the take is written through.
    lens = good_intrinsics(camera=HEAD)
    plan = plan_for_video(lens, SIZE, CameraRectification("ego", OutputGeometry((320, 240)), True))
    stored = picture_of(views["stored"])
    assert views["stored"]["size_wh"] == [320, 240] and stored.shape == (240, 320, 3)
    source = recorded_frame(output / TAKE, HEAD, 7)
    assert np.abs(stored.astype(int) - plan.remap(source).astype(int)).mean() < 6.0
    assert views["stored"]["figures"] == json.loads(json.dumps(plan.figures()))
    assert views["stored"]["warnings"] == list(plan.warnings)
    # Not the station's: its plan would have another camera matrix.
    moved = plan_for_video(
        good_intrinsics(K=camera_matrix(505.0, 318.0, 242.0).tolist()),
        SIZE,
        CameraRectification("ego", OutputGeometry((320, 240)), True),
    )
    assert views["stored"]["figures"]["K"] != moved.figures()["K"]

    # The lens's whole view, with the stored part outlined.
    whole = plan_for_video(
        lens, SIZE, CameraRectification("ego", OutputGeometry((640, 480), balance=1.0, allow_border=True), True)
    )
    corrected = picture_of(views["corrected"])
    assert views["corrected"]["size_wh"] == [640, 480] and corrected.shape == (480, 640, 3)
    assert views["corrected"]["outlined"] is True
    assert views["corrected"]["figures"] == {
        "field_of_view_deg": list(whole.field_of_view_deg),
        "outside_share": whole.outside_share,
    }
    # A whole view keeps more than the stored one, and leaves pixels the lens never filled.
    assert whole.field_of_view_deg[0] > plan.field_of_view_deg[0] and whole.outside_share > 0
    # It is the whole view's own picture but for the outline drawn on it.
    drawn = outline(corrected, whole.remap(source))
    assert (
        drawn.sum() > 200 and np.abs(corrected.astype(int) - whole.remap(source).astype(int))[~drawn].mean() < 6.0
    )
    # The take was only read, and no directory reached the page.
    assert snapshot(output / "session_a") == before and str(output) not in json.dumps(reply)


async def test_the_outline_on_the_whole_view_is_where_the_stored_picture_lies_in_it(tool, output):
    views = (await tool.frame({**ASK, "views": ["corrected"]}))["views"]
    assert sorted(views) == ["corrected"]
    source = recorded_frame(output / TAKE, HEAD, 0)
    lens = good_intrinsics(camera=HEAD)
    stored = plan_for_video(lens, SIZE, CameraRectification("ego", OutputGeometry((320, 240)), True))
    whole = plan_for_video(
        lens, SIZE, CameraRectification("ego", OutputGeometry((640, 480), balance=1.0, allow_border=True), True)
    )
    drawn = outline(picture_of(views["corrected"]), whole.remap(source))
    # The outline's sides are the columns and rows that hold a long run of it; a stray pixel is not one.
    across, down = drawn.sum(axis=0), drawn.sum(axis=1)
    columns, rows = np.flatnonzero(across > across.max() / 2), np.flatnonzero(down > down.max() / 2)
    # The stored picture's corner pixels, looked along and found again in the whole view.
    corners = np.array([[-0.5, -0.5], [319.5, 239.5]])
    placed = (corners - stored.K[:2, 2]) / np.diag(stored.K)[:2] * np.diag(whole.K)[:2] + whole.K[:2, 2]
    assert abs(columns.min() - placed[0, 0]) < 3 and abs(columns.max() - placed[1, 0]) < 3
    assert abs(rows.min() - placed[0, 1]) < 3 and abs(rows.max() - placed[1, 1]) < 3


async def test_a_session_that_holds_no_calibration_gets_the_picture_as_recorded_and_never_the_stations(
    tool, host, output
):
    (output / "session_a" / HEAD_INTRINSICS).unlink()
    # The station holds one for the role, solved since.
    freeze(host.directory, HEAD_INTRINSICS, good_record(camera=HEAD))
    reply = await tool.frame({**ASK, "frame": 3})
    why = (
        f"this take's session holds no {HEAD_INTRINSICS}, so the head camera's picture is shown only as recorded; "
        f"{NOT_THE_STATIONS}"
    )
    assert reply["headline"] == f"Shown as recorded only: {why}." and reply["calibration"] is None
    assert number_of(picture_of(reply["views"]["recorded"])) == 3
    assert reply["views"]["corrected"] == {"unavailable": why} and reply["views"]["stored"] == {"unavailable": why}
    assert NOT_THE_STATIONS == (
        "the station's current calibration is not used here, because it may not be the one the take was recorded "
        "under"
    )


async def test_a_video_whose_role_nothing_tells_is_shown_as_recorded_until_one_is_chosen(tool):
    reply = await tool.frame({**ASK, "camera": WRIST, "role": None})
    assert reply["role"] is None and reply["calibration"] is None
    assert reply["headline"] == (
        "Shown as recorded only: which of the station's cameras this video is from is not known."
    )
    assert reply["views"]["corrected"] == {"unavailable": NO_ROLE} == reply["views"]["stored"]
    # Asked for as recorded alone, nothing is said of the views that were not asked for.
    assert sorted((await tool.frame({**ASK, "camera": WRIST, "role": None, "views": ["recorded"]}))["views"]) == [
        "recorded"
    ]


async def test_a_session_file_solved_for_another_camera_or_that_cannot_be_read_is_not_corrected_with(tool, output):
    # The left wrist's role is asked of the head camera's video: the session holds no file for it.
    freeze(output / "session_a", LEFT_WRIST_INTRINSICS, good_record(camera=WRIST))
    other = await tool.frame({**ASK, "role": "wrist_left"})
    why = (
        f"the take's {LEFT_WRIST_INTRINSICS} was solved for camera '{WRIST}', not '{HEAD}'; give this video the "
        "role its camera filled when the take was recorded"
    )
    assert (
        other["views"]["stored"] == {"unavailable": why} and other["headline"] == f"Shown as recorded only: {why}."
    )
    (output / "session_a" / HEAD_INTRINSICS).write_text("{ not json")
    # The lens of a role is read once for the open video; another video is opened for the file as it is now.
    await tool.frame({**ASK, "camera": WRIST, "role": None, "views": ["recorded"]})
    unreadable = await tool.frame(ASK)
    assert unreadable["views"]["corrected"] == {
        "unavailable": f"the take's own calibration cannot be used: {HEAD_INTRINSICS} is not valid JSON"
    }


async def test_a_framing_the_planner_refuses_is_said_in_its_words_and_the_whole_view_is_still_shown(tool):
    wide = {**STORED, "balance": 1.0}
    views = (await tool.frame({**ASK, "geometry": wide}))["views"]
    assert views["stored"]["unavailable"].endswith(
        "of the corrected picture has no source pixel; lower the balance or the field-of-view scale, or allow "
        "borders"
    )
    # With no stored framing there is no part of the whole view to outline.
    assert views["corrected"]["outlined"] is False and "jpeg" in views["corrected"]


async def test_a_calibration_the_planner_cannot_use_for_this_video_leaves_only_the_picture_as_recorded(
    tool, output
):
    # Solved at another size than the take's video, with no stamp that says why.
    freeze(output / "session_a", HEAD_INTRINSICS, good_record(camera=HEAD, image_size_wh=[320, 240]))
    reply = await tool.frame(ASK)
    planner = "the calibration was solved at 320x240, which is not the 640x480 picture"
    assert reply["views"]["stored"] == {"unavailable": planner}
    assert reply["views"]["corrected"] == {
        "unavailable": f"the lens's whole view cannot be shown as one corrected picture: {planner}"
    }
    # The calibration is still named: it is what the take holds.
    assert reply["headline"].startswith("Corrected with the calibration frozen in this take's session: ")


async def test_a_calibration_file_that_states_little_is_named_by_its_file_alone(tool, output):
    bare = {key: good_record()[key] for key in ("K", "dist_coeffs", "image_size_wh")}
    freeze(output / "session_a", HEAD_INTRINSICS, {**bare, "calibrated_at": "last spring"})
    reply = await tool.frame(ASK)
    assert reply["headline"] == f"Corrected with the calibration frozen in this take's session: {HEAD_INTRINSICS}."
    assert reply["calibration"] == {
        "file": HEAD_INTRINSICS,
        "model": None,
        "rms_px": None,
        "calibrated_at": "last spring",
        "camera": None,
    }
    # The planner's gates say why nothing is corrected with it.
    assert "does not record its solve error" in reply["views"]["stored"]["unavailable"]


# --- which frame is shown ----------------------------------------------------------------------------------------


async def test_every_frame_asked_for_is_the_frame_shown_however_the_take_is_stepped_through(tool):
    # Forwards one at a time, a short way on, back one at a time, far jumps, the ends, and back again.
    steps = [0, 1, 2, 3, 20, 21, 20, 19, 18, 17, 89, 0, 60, 59, 58, 25, 24, 88, 89, 45, 44, 46, 3]
    for index in steps:
        reply = await tool.frame({**ASK, "frame": index, "views": ["recorded"]})
        assert number_of(picture_of(reply["views"]["recorded"])) == index, index
        assert reply["frame"] == index and reply["time_s"] == pytest.approx(index / FPS)


async def test_the_video_stays_open_between_frames_and_steps_back_are_answered_from_memory(tool, monkeypatch):
    decoders = Decoders(monkeypatch)
    for index in (60, 61, 62, 63):
        await tool.frame({**ASK, "frame": index, "views": ["recorded"]})
    # One decoder for all of it, one seek to get there, and none for the frames that follow one another.
    assert decoders.opened == [f"{HEAD}.mp4"] and decoders.seeks == [60] and decoders.released == 0
    for index in (62, 61, 60):
        assert (await tool.frame({**ASK, "frame": index, "views": ["recorded"]}))["frame"] == index
    assert decoders.seeks == [60]
    # A step back past what is remembered decodes the frames before it too, once.
    await tool.frame({**ASK, "frame": 59, "views": ["recorded"]})
    assert decoders.seeks == [60, 28]
    for index in range(58, 27, -1):
        reply = await tool.frame({**ASK, "frame": index, "views": ["recorded"]})
        assert number_of(picture_of(reply["views"]["recorded"])) == index
    assert decoders.seeks == [60, 28] and decoders.opened == [f"{HEAD}.mp4"]
    # A frame a short way on is walked to, which is cheaper than a seek; one far off is sought.
    await tool.frame({**ASK, "frame": 70, "views": ["recorded"]})
    assert decoders.seeks == [60, 28]
    await tool.frame({**ASK, "frame": 5, "views": ["recorded"]})
    assert decoders.seeks == [60, 28, 5]


async def test_opening_another_camera_or_take_lets_go_of_the_video_that_was_open(tool, output, monkeypatch):
    decoders = Decoders(monkeypatch)
    await tool.frame({**ASK, "views": ["recorded"]})
    await tool.frame({**ASK, "camera": WRIST, "role": None, "views": ["recorded"]})
    assert decoders.opened == [f"{HEAD}.mp4", f"{WRIST}.mp4"] and decoders.released == 1
    write_kept_take(output / "session_b" / "episode_0", {HEAD: 3})
    other = await tool.frame({**ASK, "take": "session_b/episode_0", "frame": 2, "views": ["recorded"]})
    assert other["take"] == "session_b/episode_0" and other["frames"] == 3
    assert len(decoders.opened) == 3 and decoders.released == 2
    await tool.aclose()
    assert decoders.released == 3


@pytest.mark.parametrize("lost", [False, True])
async def test_a_decoder_that_does_not_land_on_the_frame_it_was_sent_to_is_walked_to_it(
    host, output, monkeypatch, lost
):
    # One that lands on every twelfth frame only, and one that cannot say where it landed at all.
    decoders = Decoders(monkeypatch, seeks_to=12, lost=lost)
    made = TakeInspection(host=host, output_root=output, run=planned)
    for index in (50, 30, 29, 77, 5, 60):
        reply = await made.frame({**ASK, "frame": index, "views": ["recorded"]})
        assert number_of(picture_of(reply["views"]["recorded"])) == index, index
    # A decoder that cannot say where it is is opened again and walked from the start.
    assert (len(decoders.opened) > 1) == lost
    await made.aclose()


async def test_the_frames_remembered_are_bounded_by_the_memory_they_take(tool, monkeypatch):
    one = 640 * 480 * 3
    monkeypatch.setattr(take_inspection, "_FRAME_CACHE_BYTES", 3 * one)
    for index in (10, 11, 12, 13, 14):
        await tool.frame({**ASK, "frame": index, "views": ["recorded"]})
    assert list(tool._video.frames) == [12, 13, 14]
    # A step back past what is remembered decodes no more frames before it than may be remembered.
    reply = await tool.frame({**ASK, "frame": 11, "views": ["recorded"]})
    assert number_of(picture_of(reply["views"]["recorded"])) == 11 and list(tool._video.frames) == [9, 10, 11]
    # With room for less than one frame, the frame asked for is still kept: it is the one being shown.
    monkeypatch.setattr(take_inspection, "_FRAME_CACHE_BYTES", one // 2)
    for index in (30, 29, 28):
        reply = await tool.frame({**ASK, "frame": index, "views": ["recorded"]})
        assert number_of(picture_of(reply["views"]["recorded"])) == index
        assert list(tool._video.frames) == [index]


async def test_the_plans_kept_for_the_open_video_are_few_and_made_once(tool, monkeypatch):
    made = []
    real = take_inspection.plan_for_video

    def counted(lens, size, asked):
        made.append(asked.geometry.size_wh)
        return real(lens, size, asked)

    monkeypatch.setattr(take_inspection, "plan_for_video", counted)
    for index in range(4):
        await tool.frame({**ASK, "frame": index})
    # The stored framing and the whole view, planned once for all four frames.
    assert made == [(320, 240), (640, 480)]
    for side in (200, 240, 280, 320, 360):
        await tool.frame({**ASK, "max_side": side, "views": ["corrected"]})
    assert len(tool._video.plans) == take_inspection._MAX_PLANS == 4
    # Every plan kept counts against the budget, the newest too. The stored framing is corrected at twice its
    # size here, 640 by 480, which is over this budget by itself; the whole view at 440 by 330 is under it.
    monkeypatch.setattr(take_inspection, "_MAX_PLAN_PIXELS", 200_000)
    # A running backend has one budget from its start; the plans made under the other one go first.
    tool._video.plans.clear()
    made.clear()
    reply = await tool.frame({**ASK, "max_side": 440})
    assert made == [(320, 240), (440, 330)] and picture_of(reply["views"]["corrected"]).shape == (330, 440, 3)
    assert [key[0] for key in tool._video.plans] == ["corrected"]
    assert 0 < tool._video._plan_pixels() <= 200_000
    # The plan that is over the budget by itself is made again for each frame, and shown all the same; the one
    # that fits is made once.
    made.clear()
    reply = await tool.frame({**ASK, "frame": 9, "max_side": 440})
    assert made == [(320, 240)] and number_of(picture_of(reply["views"]["recorded"])) == 9
    assert "jpeg" in reply["views"]["stored"] and [key[0] for key in tool._video.plans] == ["corrected"]
    # Two plans that fit one by one and not together: the one made last stays, and the older is let go of.
    monkeypatch.setattr(take_inspection, "_MAX_PLAN_PIXELS", 400_000)
    made.clear()
    await tool.frame({**ASK, "frame": 9, "max_side": 440})
    assert made == [(320, 240), (440, 330)] and [key[0] for key in tool._video.plans] == ["corrected"]
    assert tool._video._plan_pixels() <= 400_000
    # With a budget no plan fits, none is kept, and the views are still made.
    monkeypatch.setattr(take_inspection, "_MAX_PLAN_PIXELS", 100)
    tool._video.plans.clear()
    reply = await tool.frame({**ASK, "frame": 3, "max_side": 440})
    assert number_of(picture_of(reply["views"]["recorded"])) == 3 and "jpeg" in reply["views"]["stored"]
    assert len(tool._video.plans) == 0
    # A refusal that is kept holds no maps.
    await tool.frame({**ASK, "max_side": 440, "geometry": {**STORED, "balance": 1.0}})
    assert tool._video._plan_pixels() == 0 and len(tool._video.plans) >= 1


async def test_a_video_shorter_than_the_take_says_it_is_reports_damage_and_not_another_frame(tool, output):
    episode = write_kept_take(output / "session_b" / "episode_0", {HEAD: 6})
    root = zarr.open_group(str(episode), mode="a")
    del root[HEAD]
    root.create_group(HEAD).create_array("capture_time", data=100.0 + np.arange(12) / FPS)
    short = {**ASK, "take": "session_b/episode_0", "views": ["recorded"]}
    assert (await tool.frame({**short, "frame": 5}))["frames"] == 12
    # The frame after the last one the video holds, and one a seek away.
    await refused(tool.frame({**short, "frame": 6}), 409, f"{HEAD}.mp4 ends before frame 6; the take is damaged")
    await refused(tool.frame({**short, "frame": 11}), 409, f"{HEAD}.mp4 ends before frame 11; the take is damaged")
    await refused(tool.frame({**short, "frame": 12}), 400, "frame must be from 0 to 11: the take holds 12 frames")


async def test_a_camera_the_take_does_not_hold_or_holds_nothing_of_is_refused(tool, output):
    await refused(tool.frame({**ASK, "camera": "side_camera"}), 409, "camera 'side_camera' is not in this take")
    episode = write_kept_take(output / "session_b" / "episode_0", {HEAD: 3, WRIST: 0})
    (episode / f"{WRIST}.mp4").write_bytes(b"not a video")
    await refused(
        tool.frame({**ASK, "take": "session_b/episode_0", "camera": WRIST}),
        409,
        f"{WRIST}.mp4 could not be opened",
    )
    empty = write_kept_take(output / "session_d" / "episode_0", {HEAD: 2, WRIST: 2})
    root = zarr.open_group(str(empty), mode="a")
    del root[WRIST]
    root.create_group(WRIST).create_array("capture_time", data=np.zeros(0))
    await refused(
        tool.frame({**ASK, "take": "session_d/episode_0", "camera": WRIST}),
        409,
        f"this take holds no frames of camera '{WRIST}'",
    )


async def test_a_video_that_changes_its_picture_size_or_trips_its_decoder_is_refused_and_closed(
    tool, monkeypatch, caplog
):
    await tool.frame({**ASK, "views": ["recorded"]})
    monkeypatch.setattr(take_inspection._OpenVideo, "frame", lambda video, index: numbered(index, (320, 240)))
    await refused(tool.frame(ASK), 409, f"{HEAD}.mp4 changes its picture size; the take is damaged")

    def trips(video, index):
        raise RuntimeError("the decoder gave up")

    monkeypatch.setattr(take_inspection._OpenVideo, "frame", trips)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        await refused(tool.frame(ASK), 409, TAKE_UNREADABLE)
    # A decoder left in an unknown place is not read from again.
    assert "A frame of a take could not be shown" in caplog.text and tool._video is None


# --- a take recorded already corrected, and one that cannot say --------------------------------------------------


async def test_a_take_recorded_corrected_shows_what_was_recorded_as_the_stored_framing_and_says_why_no_more(
    tool, output
):
    take = corrected_session(output)
    reply = await tool.frame({"take": take, "camera": HEAD, "frame": 4, "max_side": 640})
    assert reply["recorded"] == RECORDED_CORRECTED and reply["role"] is None
    words = f"{HEAD_INTRINSICS} (pinhole lens model, error 0.21 px, calibrated 2026-03-04 10:20)"
    assert reply["headline"] == (
        f"This take was recorded already corrected, with a correction built from {words}: the picture as recorded "
        "is the stored framing."
    )
    assert reply["calibration"] == {
        "file": HEAD_INTRINSICS,
        "model": "pinhole",
        "rms_px": 0.21,
        "calibrated_at": "2026-03-04T10:20:30+00:00",
        "camera": None,
    }
    views = reply["views"]
    assert number_of(picture_of(views["recorded"])) == 4
    # The lens's picture was not kept: neither it nor the lens's whole view is made up.
    assert views["corrected"] == {"unavailable": LENS_VIEW_NOT_KEPT}
    assert LENS_VIEW_NOT_KEPT == (
        "this take was recorded already corrected: the picture the lens delivered was not kept, and it cannot be "
        "made from the corrected one"
    )
    stored = views["stored"]
    assert stored["same_as_recorded"] is True and stored["jpeg"] == views["recorded"]["jpeg"]
    alone = await tool.frame({"take": take, "camera": HEAD, "frame": 4, "views": ["recorded"]})
    assert sorted(alone["views"]) == ["recorded"]
    assert stored["problem"] is None
    plan = plan_rectification(good_intrinsics(camera=HEAD), SIZE, OutputGeometry(SIZE))
    figures = plan.figures()
    assert stored["figures"] == {
        "outside_share": figures["outside_share"],
        "field_of_view_deg": figures["field_of_view_deg"],
        "source_pixels_per_output_pixel": figures["source_pixels_per_output_pixel"],
        "principal_point": figures["principal_point"],
        "K": figures["K"],
        "oversample": 1,
        "table_size_wh": [640, 480],
    }


async def test_a_record_that_does_not_describe_the_take_s_video_gives_no_figures_and_says_so(tool, output):
    take = corrected_session(output, image_size_wh=[960, 720])
    stored = (await tool.frame({"take": take, "camera": HEAD, "frame": 0, "views": ["stored"]}))["views"]["stored"]
    assert stored["same_as_recorded"] is True and stored["figures"] is None
    assert stored["problem"] == (
        "this take's rectification.json says its corrected picture is 960x720, and its video is 640x480: the "
        "record is not of this video"
    )
    (output / "session_c" / RECORD_NAME).write_text(json.dumps({"cameras": {HEAD: {"rectified": True}}}))
    await tool.frame({**ASK, "views": ["recorded"]})
    bare = await tool.frame({"take": take, "camera": HEAD, "frame": 0, "views": ["stored"]})
    assert bare["views"]["stored"]["problem"] == (
        "this take's video was recorded corrected, and rectification.json: K must be a finite 3x3 matrix"
    )
    # A record that names no calibration file leaves the headline without one.
    assert bare["calibration"] is None and bare["headline"] == (
        "This take was recorded already corrected: the picture as recorded is the stored framing."
    )


async def test_a_record_s_figures_reach_the_page_only_in_the_shape_a_page_can_show(tool, output):
    take = corrected_session(
        output,
        outside_share=10**400,
        field_of_view_deg=[90.0, "tall"],
        source_pixels_per_output_pixel="dense",
        table_size_wh=[640],
        oversample=True,
        K=[[400.0, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]],
    )
    stored = (await tool.frame({"take": take, "camera": HEAD, "frame": 0, "views": ["stored"]}))["views"]["stored"]
    assert stored["figures"] == {
        "outside_share": None,
        "field_of_view_deg": None,
        "source_pixels_per_output_pixel": None,
        "principal_point": [319.5, 239.5],
        "K": [[400.0, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]],
        "oversample": None,
        "table_size_wh": None,
    }
    assert take_inspection._matrix([[1, 2, 3], [4, 5], [7, 8, 9]]) is None and take_inspection._matrix("K") is None


async def test_a_take_that_cannot_say_how_it_was_recorded_is_shown_as_recorded_and_nothing_is_corrected(
    tool, output
):
    (output / "session_a" / RECORD_NAME).write_text("{ not json")
    reply = await tool.frame({**ASK, "frame": 2})
    assert reply["recorded"] == UNKNOWN and reply["calibration"] is None
    assert reply["headline"] == f"Shown as recorded only: {RECORD_UNREADABLE}."
    assert number_of(picture_of(reply["views"]["recorded"])) == 2
    # Unknown is never taken for "as received": corrected again, a corrected picture would be bent.
    assert reply["views"]["corrected"] == {"unavailable": RECORD_UNREADABLE} == reply["views"]["stored"]


# --- what a request may ask for ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "status", "detail"),
    [
        ({"take": None}, 400, "take must be a path under the recording output"),
        ({"take": " "}, 400, "take must be a path under the recording output"),
        ({"camera": None}, 400, "cameras must name each camera video of the take by its plain name"),
        ({"camera": "../head"}, 400, "cameras must name each camera video of the take by its plain name"),
        ({"role": "nose"}, 400, "role must be one of ego, wrist_left, wrist_right, or left out"),
        ({"role": 1}, 400, "role must be one of ego, wrist_left, wrist_right, or left out"),
        ({"frame": None}, 400, "frame must be a whole number of at least 0"),
        ({"frame": -1}, 400, "frame must be a whole number of at least 0"),
        ({"frame": 1.5}, 400, "frame must be a whole number of at least 0"),
        ({"frame": True}, 400, "frame must be a whole number of at least 0"),
        ({"views": []}, 400, "views must name one or more of recorded, corrected, stored"),
        ({"views": ["rectified"]}, 400, "views must name one or more of recorded, corrected, stored"),
        ({"views": "stored"}, 400, "views must name one or more of recorded, corrected, stored"),
        ({"max_side": 0}, 400, "max_side must be a whole number of at least 1"),
        ({"max_side": "wide"}, 400, "max_side must be a whole number of at least 1"),
        ({"geometry": "small"}, 400, "geometry must be an object"),
        (
            {"geometry": {**STORED, "output_size_wh": [321, 240]}},
            409,
            "the output size must be even in both directions, and 321x240 is not",
        ),
    ],
)
async def test_a_request_that_asks_for_what_cannot_be_shown_is_refused_before_any_take_is_opened(
    tool, host, change, status, detail
):
    await refused(tool.frame({**ASK, **change}), status, detail)
    assert host.resolved == []


def test_a_request_gets_every_view_a_bounded_size_and_the_copys_own_framing_unless_it_says_otherwise():
    plain = parse_frame_request({"take": TAKE, "camera": HEAD, "frame": 3})
    assert plain.views == ("recorded", "corrected", "stored") and plain.max_side == 960 and plain.role is None
    # The framing a copy gets when nothing is chosen, with the oversample left to what the picture needs.
    assert plain.geometry.size_wh == (640, 480) and plain.oversample_as_needed
    asked = parse_frame_request({**ASK, "views": ["stored", "recorded"], "geometry": {**STORED, "oversample": 2}})
    # In the order the views are always shown, whatever order they were asked for in.
    assert asked.views == ("recorded", "stored")
    assert asked.geometry.oversample == 2 and not asked.oversample_as_needed
    # A size is held to the bounds, not refused: a page asks for the size its window has.
    assert parse_frame_request({**ASK, "max_side": 16}).max_side == 160
    assert parse_frame_request({**ASK, "max_side": 5000}).max_side == 1280


async def test_no_view_is_sent_larger_than_the_size_asked_for_and_its_own_size_is_still_said(tool):
    views = (await tool.frame({**ASK, "max_side": 200}))["views"]
    for name, own in (("recorded", [640, 480]), ("stored", [320, 240])):
        assert views[name]["size_wh"] == own and max(picture_of(views[name]).shape[:2]) == 200
    # The whole view is planned at the size it is sent at.
    assert views["corrected"]["size_wh"] == [200, 150] and picture_of(views["corrected"]).shape == (150, 200, 3)


def test_a_stored_framing_far_wider_than_the_whole_view_is_not_outlined():
    whole = np.zeros((120, 160, 3), np.uint8)
    whole_K = np.array([[80.0, 0.0, 79.5], [0.0, 80.0, 59.5], [0.0, 0.0, 1.0]])
    # A framing whose corners lie hundreds of pictures outside the whole view.
    wide = SimpleNamespace(
        size_wh=(640, 480), K=np.array([[0.01, 0.0, 319.5], [0.0, 0.01, 239.5], [0.0, 0.0, 1.0]])
    )
    assert take_inspection._outlined(whole, whole_K, wide) is whole
    near = SimpleNamespace(
        size_wh=(160, 120), K=np.array([[160.0, 0.0, 79.5], [0.0, 160.0, 59.5], [0.0, 0.0, 1.0]])
    )
    assert take_inspection._outlined(whole, whole_K, near).any()


# --- letting go of the open video --------------------------------------------------------------------------------


async def test_the_open_video_is_closed_once_nothing_has_asked_for_a_while_and_opened_again_when_asked(
    host, output, monkeypatch
):
    decoders = Decoders(monkeypatch)
    made = TakeInspection(host=host, output_root=output, run=planned, idle_seconds=0.2)
    await made.frame({**ASK, "views": ["recorded"]})
    # A request within the wait starts it anew.
    await asyncio.sleep(0.12)
    await made.frame({**ASK, "frame": 1, "views": ["recorded"]})
    await asyncio.sleep(0.12)
    assert decoders.released == 0 and made._video is not None
    for _ in range(200):
        if decoders.released:
            break
        await asyncio.sleep(0.01)
    assert decoders.released == 1 and made._video is None and made._idle is None
    reply = await made.frame({**ASK, "frame": 2, "views": ["recorded"]})
    assert number_of(picture_of(reply["views"]["recorded"])) == 2 and len(decoders.opened) == 2
    await made.aclose()
    assert decoders.released == 2 and made._idle is None


async def test_a_refused_request_still_starts_the_wait_and_closing_with_nothing_open_is_harmless(host, output):
    made = TakeInspection(host=host, output_root=output, run=planned, idle_seconds=60.0)
    await refused(made.frame({**ASK, "frame": 500}), 400)
    assert made._idle is not None and made._video is not None
    await made.aclose()
    assert made._idle is None and made._video is None
    await TakeInspection(host=host, output_root=output, run=planned).aclose()


async def test_decoding_and_planning_run_on_the_planning_worker_and_the_listing_off_the_event_loop(
    tool, monkeypatch
):
    ran_on = {}
    reply, listing = take_inspection._frame_reply, take_inspection.take_listing

    def replied(*arguments):
        ran_on["frame"] = threading.current_thread()
        return reply(*arguments)

    def listed(*arguments):
        ran_on["listing"] = threading.current_thread()
        return listing(*arguments)

    monkeypatch.setattr(take_inspection, "_frame_reply", replied)
    monkeypatch.setattr(take_inspection, "take_listing", listed)
    await tool.frame({**ASK, "views": ["recorded"]})
    await tool.takes("")
    # One plan at a time, on the worker every plan of the tool is made on; the event loop is never held.
    assert ran_on["frame"].name.startswith("egocap-planning")
    assert ran_on["listing"] is not threading.current_thread()


def test_the_limits_the_guide_states_are_the_ones_in_force():
    # CALIBRATION_TOOLS.md and the backend README state these to the operator and the maintainer.
    assert (take_inspection._MIN_SIDE, take_inspection._MAX_SIDE) == (160, 1280)
    assert take_inspection._FRAME_CACHE_BYTES == 256 * 1024 * 1024
    assert take_inspection._IDLE_SECONDS == 60.0
    # What a take's files may claim: a day of frames at 120 a second, and the planner's largest picture.
    assert take_inspection.MAX_TAKE_FRAMES == 24 * 60 * 60 * 120 == 10_368_000
    assert take_inspection.MAX_PICTURE_PIXELS == 4096 * 4096
    # The maps kept may take as much as the frames kept, at eight bytes a pixel; and that holds the largest
    # stored framing with the largest whole view, so the two plans of one frame are always kept together.
    assert (take_inspection._MAX_PLANS, take_inspection._MAX_PLAN_PIXELS) == (4, 32 * 1024 * 1024)
    assert take_inspection._MAX_PLAN_PIXELS * 8 == take_inspection._FRAME_CACHE_BYTES
    assert 4096 * 4096 + (3 * 1280) * (3 * 960) <= take_inspection._MAX_PLAN_PIXELS


async def test_the_copy_the_command_line_makes_is_what_the_stored_view_showed(tool, output, tmp_path):
    shown = (await tool.frame({**ASK, "frame": 5, "views": ["stored"]}))["views"]["stored"]
    out = tmp_path / "copy" / "episode_0"
    cameras = {HEAD: CameraRectification("ego", OutputGeometry((320, 240)), oversample_as_needed=True)}
    record = rectify_episode(output / TAKE, out, cameras, encoder="opencv_mp4v")
    assert record["cameras"][HEAD]["K"] == shown["figures"]["K"]
    video = cv2.VideoCapture(str(out / f"{HEAD}.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, 5)
    _decoded, written = video.read()
    video.release()
    # Only the copy's own encoding and the view's JPEG separate them.
    assert np.abs(written.astype(int) - picture_of(shown).astype(int)).mean() < 8.0


# --- a take that is not in the session it was recorded in --------------------------------------------------------


async def test_a_take_outside_its_recorded_session_is_unknown_and_nothing_of_it_is_shown_corrected(tool, output):
    # A folder that carries no mark of the recorder, with a lens file beside the take as a session would hold it.
    write_kept_take(output / "loose" / "episode_0", {HEAD: 6}, marked=False)
    freeze(output / "loose", HEAD_INTRINSICS, good_record(camera=HEAD))
    row = (await tool.describe("loose/episode_0"))["cameras"][0]
    # In the words a copy of it is refused with, and no role is asked of a video nothing will be corrected for.
    assert (row["recorded"], row["recorded_note"]) == (UNKNOWN, TAKE_OUTSIDE_SESSION)
    assert (row["role"], row["role_told_by"]) == (None, None)
    reply = await tool.frame({**ASK, "take": "loose/episode_0", "frame": 2})
    assert reply["recorded"] == UNKNOWN and reply["calibration"] is None
    assert reply["headline"] == f"Shown as recorded only: {TAKE_OUTSIDE_SESSION}."
    assert number_of(picture_of(reply["views"]["recorded"])) == 2
    # Had it been recorded corrected and moved, correcting it here would bend it a second time.
    assert reply["views"]["corrected"] == {"unavailable": TAKE_OUTSIDE_SESSION} == reply["views"]["stored"]


# --- what is not read through a link -----------------------------------------------------------------------------


async def test_a_video_that_is_a_link_is_no_camera_of_the_take(tool, output, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    video = output / TAKE / f"{WRIST}.mp4"
    shutil.move(video, elsewhere / "kept_apart.mp4")
    video.symlink_to(elsewhere / "kept_apart.mp4")
    described = await tool.describe(TAKE)
    assert [row["camera"] for row in described["cameras"]] == [HEAD]
    await refused(
        tool.frame({**ASK, "camera": WRIST, "role": "wrist_left"}), 409, f"camera {WRIST!r} is not in this take"
    )


@pytest.mark.parametrize("what", ["a link", "a pipe"])
async def test_a_session_lens_file_a_recorder_did_not_write_is_not_read_and_the_frame_says_so(
    tool, output, tmp_path, monkeypatch, what
):
    lens = output / "session_a" / HEAD_INTRINSICS
    lens.unlink()
    if what == "a link":
        lens.symlink_to(freeze(tmp_path / "elsewhere", "placed_by_hand.json", good_record(camera=HEAD)))
    else:
        os.mkfifo(lens)
    read = take_inspection.files._file_bytes

    def guarded(path):
        # A pipe that is opened holds its reader, and with it the one planning worker, for ever.
        assert Path(path) != lens, f"{Path(path).name} was opened"
        return read(path)

    monkeypatch.setattr(take_inspection.files, "_file_bytes", guarded)
    described = await tool.describe(TAKE)
    # As for a session that holds none: nothing is named for the role, and the station's role stands in.
    assert described["lenses"]["ego"] is None
    assert [(row["role"], row["role_told_by"]) for row in described["cameras"]][0] == ("ego", "station")
    reply = await tool.frame({**ASK, "frame": 2})
    said = (
        f"in this take's session {HEAD_INTRINSICS} is not a file a recorder wrote (it is a link, or no regular "
        "file), so it is not read; the head camera's picture is shown only as recorded, and never with the "
        "station's calibration"
    )
    # Short enough to be shown whole: a sentence that is cut says less than it means.
    assert len(said) < 300
    assert reply["headline"] == f"Shown as recorded only: {said}." and reply["calibration"] is None
    assert number_of(picture_of(reply["views"]["recorded"])) == 2
    assert reply["views"]["corrected"] == {"unavailable": said} == reply["views"]["stored"]


# --- what a take's files claim --------------------------------------------------------------------------------


async def test_a_take_is_described_from_the_shape_of_its_times_and_their_two_ends_alone(tool, monkeypatch):
    def every_row(self, camera, latency_s=0.0):
        raise AssertionError(f"every frame time of {camera} was read")

    monkeypatch.setattr(CalibrationTake, "camera_times", every_row)
    described = await tool.describe(TAKE)
    assert [(row["frames"], row["duration_s"]) for row in described["cameras"]] == [
        (FRAMES, pytest.approx((FRAMES - 1) / FPS)),
        (5, pytest.approx(4 / FPS)),
    ]


def claiming(output: Path, rows: int) -> str:
    """A take whose head camera's frame times claim ``rows`` rows and store none: a few hundred bytes."""
    episode = output / "session_claims" / "episode_0"
    write_kept_take(episode, {HEAD: 3})
    root = zarr.open_group(str(episode), mode="a")
    del root[HEAD]
    root.create_group(HEAD).create_array("capture_time", shape=(rows,), dtype="float64")
    return "session_claims/episode_0"


async def test_a_take_that_claims_more_frames_than_a_day_holds_is_refused_before_anything_of_it_is_read(
    tool, output, monkeypatch
):
    most = take_inspection.MAX_TAKE_FRAMES
    take = claiming(output, most + 1)

    def read(*args, **options):
        raise AssertionError("a row of the claimed frame times, or the video, was read")

    monkeypatch.setattr(CalibrationTake, "camera_times", read)
    monkeypatch.setattr(CalibrationTake, "camera_time_span", read)
    monkeypatch.setattr(take_inspection.cv2, "VideoCapture", read)
    said = (
        f"this take claims {most + 1} frames of camera {HEAD!r}, more than the {most} a day of recording holds "
        "at 120 frames a second, so it is not opened"
    )
    await refused(tool.describe(take), 409, said)
    await refused(tool.frame({**ASK, "take": take}), 409, said)
    assert tool._video is None


async def test_a_take_of_as_many_frames_as_a_day_holds_is_still_described(tool, output, monkeypatch):
    # The largest claim that is believed, lowered for the test: the bound itself is not a refusal.
    monkeypatch.setattr(take_inspection, "MAX_TAKE_FRAMES", 3)
    episode = write_kept_take(output / "session_short" / "episode_0", {HEAD: 3})
    assert episode.is_dir()
    described = await tool.describe("session_short/episode_0")
    assert described["cameras"][0]["frames"] == 3
    reply = await tool.frame({**ASK, "take": "session_short/episode_0", "frame": 2, "views": ["recorded"]})
    assert number_of(picture_of(reply["views"]["recorded"])) == 2


class Declaring:
    """A video that declares a picture size and must not be decoded."""

    size = (0, 0)
    released = 0

    def __init__(self, path):
        self.path = path

    def isOpened(self):  # noqa: N802 -- the decoder's own name
        return True

    def get(self, what):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.size[0], cv2.CAP_PROP_FRAME_HEIGHT: self.size[1]}.get(what, 30.0)

    def read(self):
        raise AssertionError("a frame was decoded")

    grab = set = read

    def release(self):
        type(self).released += 1


@pytest.mark.parametrize(
    "declared, said",
    [
        (
            (16000, 12000),
            f"{HEAD}.mp4 declares a picture of 16000x12000, and a picture of more than 16777216 pixels is not "
            "opened here",
        ),
        (
            (40000, 400),
            f"{HEAD}.mp4 declares a picture of 40000x400, and no picture of more than 32766 pixels a side is "
            "corrected",
        ),
    ],
)
async def test_a_video_that_declares_a_picture_too_large_is_refused_before_a_frame_of_it_is_decoded(
    tool, monkeypatch, declared, said
):
    monkeypatch.setattr(Declaring, "size", declared)
    monkeypatch.setattr(Declaring, "released", 0)
    monkeypatch.setattr(take_inspection.cv2, "VideoCapture", Declaring)
    await refused(tool.frame({**ASK, "views": ["recorded"]}), 409, said)
    # The decoder that was opened to read the claim is given back, and nothing stays open.
    assert Declaring.released == 1 and tool._video is None


# --- names on a disk that ignores case ---------------------------------------------------------------------------


async def test_a_folder_of_copies_is_left_out_of_the_listing_however_its_name_is_cased(tool, output):
    for name in ("SESSION_A_ALIGNED", "Session_b_Rectified", "session_c_aligned"):
        (output / name / "episode_0").mkdir(parents=True)
    top = await tool.takes("")
    assert [entry["name"] for entry in top["entries"]] == ["session_a"]


# --- where the copy of a take would go, as its description says it -----------------------------------------------


async def test_a_take_whose_copy_has_no_place_is_described_with_the_sentence_a_copy_is_refused_with(
    tool, output, tmp_path
):
    write_kept_take(output / "episode_7", {HEAD: 3}, marked=False)
    loose = (await tool.describe("episode_7"))["copy"]
    assert loose == {"name": None, "exists": False, "problem": take_inspection.TAKE_IN_NO_SESSION}
    (output / "session_a_rectified").symlink_to(tmp_path)
    linked = (await tool.describe(TAKE))["copy"]
    assert linked["name"] is None and linked["exists"] is False
    assert linked["problem"].startswith("session_a_rectified is a link, and a corrected copy is written only into")
    # Nothing was made by asking.
    assert list(tmp_path.glob("episode_*")) == [] and not (output.parent / "recordings_rectified").exists()


# --- a calibration file written in a layout newer than this build reads ----------------------------------------

NEWER_LAYOUT = (
    f"{HEAD_INTRINSICS} is written in layout 2, and this software reads up to layout 1: update the software, "
    "or calibrate again with this one"
)


async def test_a_session_lens_file_in_a_newer_layout_is_named_and_none_of_its_keys_is_taken_for_what_it_says(
    tool, host, output
):
    # A newer layout may mean something else by the keys this build knows: the file is there, and that is all.
    freeze(output / "session_a", HEAD_INTRINSICS, good_record(camera=WRIST, schema_version=2))
    host.roles = {"ego": HEAD, "wrist_left": None, "wrist_right": None}
    described = await tool.describe(TAKE)
    assert described["lenses"]["ego"] == {
        "file": HEAD_INTRINSICS,
        "model": None,
        "rms_px": None,
        "calibrated_at": None,
        "camera": None,
        # Said, so that the page does not offer it as the calibration a copy would be made with.
        "problem": LENS_UNREADABLE,
    }
    # The camera it is stamped for is not read either: the wrist camera is not told to fill the head's role.
    roles = {row["camera"]: (row["role"], row["role_told_by"]) for row in described["cameras"]}
    assert roles == {HEAD: ("ego", "station"), WRIST: (None, None)}


async def test_a_frame_is_not_corrected_with_a_lens_file_in_a_newer_layout_and_the_sentence_says_why(tool, output):
    freeze(output / "session_a", HEAD_INTRINSICS, good_record(camera=HEAD, schema_version=2))
    reply = await tool.frame(ASK)
    why = f"the take's own calibration cannot be used: {NEWER_LAYOUT}"
    assert reply["views"]["corrected"] == {"unavailable": why} == reply["views"]["stored"]
    assert reply["headline"] == f"Shown as recorded only: {why}."
    # The picture as recorded needs no lens, and is shown.
    assert number_of(picture_of(reply["views"]["recorded"])) == 0
