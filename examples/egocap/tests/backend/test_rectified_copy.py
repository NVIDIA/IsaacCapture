# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The corrected copy of a kept take as a job, without HTTP: started, watched, held while a take is recorded,
cancelled, and what it leaves behind. The copy is the library's own, run on synthetic takes; where a test must
catch a copy in the middle, the library is held at a frame and let go again."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path

import cv2
import pytest

from egocap.calibration import rectify_take
from egocap.calibration.files import HEAD_INTRINSICS, LEFT_WRIST_INTRINSICS, WRIST_OFFSETS
from egocap.calibration.rectify import OutputGeometry, plan_rectification
from egocap.calibration.rectify_take import (
    DEFAULT_ENCODER,
    DEFAULT_QUALITY,
    RECORD_NAME,
    RectifyTakeError,
    rectify_episode,
)
from egocap.recording.episode_layout import CALIBRATION_RECORD, MANIFEST_DIR
from egocap_web import rectified_copy, setup_checks
from egocap_web.calibration_common import CalibrationRefusal
from egocap_web.glove_pairs import ARCHIVE_NAMES
from egocap_web.recordings import BROWSING_OFF
from egocap_web.rectified_copy import (
    CANCELLED,
    COPY_FAILED,
    COPY_RUNNING,
    DONE,
    FAILED,
    IDLE,
    NO_COPY_RUNNING,
    NO_VIDEO,
    NOTHING_WRITTEN,
    PAUSED,
    READING,
    RUNNING,
    STOPPING,
    WRITTEN,
    RectifiedCopyService,
    copy_options,
    parse_copy_request,
)
from tests.backend.kept_takes import HEAD, WRIST, TakeHostDouble, freeze, holdings, snapshot, write_kept_take
from tests.recording.unit.calibration_rectify_helpers import camera_matrix, good_intrinsics, good_record

TAKE = "session_a/episode_0"
BUSY = "finish the take being recorded first"
#: A copy as the page asks for one, with the writer that needs no ffmpeg on the machine.
GEOMETRY = {"output_size_wh": [640, 480], "balance": 0.0, "fov_scale": 1.0, "allow_border": False, "K": None}
BODY = {"take": TAKE, "cameras": {HEAD: "ego"}, "geometry": GEOMETRY, "encoder": "opencv_mp4v"}
FRAMES = 6


@pytest.fixture(autouse=True)
def recordings_may_be_browsed(monkeypatch):
    # The take tools are held to the recordings browser's switch; a test of the switch sets it for itself.
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "1")


@pytest.fixture
def output(tmp_path) -> Path:
    """A recording output with one kept take of two cameras, whose session froze the head camera's lens."""
    made = tmp_path / "recordings"
    write_kept_take(made / TAKE, {HEAD: FRAMES, WRIST: 4})
    freeze(made / "session_a", HEAD_INTRINSICS, good_record(camera=HEAD))
    return made


@pytest.fixture
def host(tmp_path, output) -> TakeHostDouble:
    return TakeHostDouble(tmp_path / "calibration", output)


class Held:
    """The library's copy, held before it reports a frame until the test lets it go on."""

    def __init__(self, at: int = 2) -> None:
        self.at = at
        self.reached = threading.Event()
        self.go = threading.Event()
        #: Set when the copy is over, with what it raised if it raised: it may never come to the held frame.
        self.over = threading.Event()
        self.raised: BaseException | None = None

    def __call__(self, episode, out, cameras, *, progress, **options):
        def held(camera, written, declared):
            if written == self.at and not self.reached.is_set():
                self.reached.set()
                assert self.go.wait(20)
            progress(camera, written, declared)

        try:
            return rectify_episode(episode, out, cameras, progress=held, **options)
        except BaseException as raised:
            self.raised = raised
            raise
        finally:
            self.over.set()

    async def wait(self) -> None:
        """Until the copy is held at its frame. A copy that ended before it fails the test at once, with what
        the library raised: waited out, it would say only that the frame never came."""
        for _ in range(4000):
            if self.reached.is_set() or self.over.is_set():
                break
            await asyncio.sleep(0.005)
        assert self.reached.is_set(), f"the copy was over before it wrote frame {self.at}: {self.raised!r}"


#: Room on the recordings disk that no test of anything else is held for.
ROOMY = 1024**4


def service(host: TakeHostDouble, rectify=rectify_episode, **options) -> RectifiedCopyService:
    """The job over a host double, looking at the recorder every hundredth of a second, on a disk with room
    whatever the disk under the test has."""
    options = {"watch_seconds": 0.01, "free_bytes": lambda path: ROOMY, **options}
    return RectifiedCopyService(host=host, output_root=host.output_root, rectify=rectify, **options)


async def finished(tool: RectifiedCopyService) -> dict:
    """The job once its copy has ended, however it ended."""
    await asyncio.wait_for(tool._job.task, 30)
    return tool.status()


async def until(condition, what: str) -> None:
    for _ in range(2000):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"never happened: {what}")


async def refused(work, status: int, detail: str | None = None) -> CalibrationRefusal:
    with pytest.raises(CalibrationRefusal) as caught:
        await work
    assert caught.value.status == status, caught.value.detail
    if detail is not None:
        assert caught.value.detail == detail
    return caught.value


# --- a copy from start to end ---------------------------------------------------------------------------------


async def test_before_any_copy_the_job_is_idle_and_the_options_say_what_a_copy_can_be_asked_for(host):
    tool = service(host)
    overview = await tool.overview()
    assert overview == {"job": {"state": IDLE}, "options": copy_options(), "browsing_off": None}
    await tool.aclose()


async def test_a_copy_is_written_beside_the_session_in_the_background_and_only_reads_the_take(host, output):
    tool = service(host)
    before = snapshot(output / "session_a")
    started = await tool.start(BODY)
    assert started["job"]["state"] == RUNNING and started["job"]["take"] == TAKE
    assert started["job"]["cameras"] == {HEAD: "ego"} and started["options"] == copy_options()
    job = await finished(tool)

    assert (job["state"], job["message"], job["progress"], job["paused"]) == (DONE, WRITTEN, 1.0, False)
    assert (job["encoder"], job["quality"]) == ("opencv_mp4v", None)
    result = job["result"]
    # Named as takes are, under the recording output: no directory reaches the page.
    assert result["copy"] == "session_a_rectified/episode_0" and str(output) not in json.dumps(job)
    copy = output / "session_a_rectified" / "episode_0"
    assert sorted(path.name for path in copy.iterdir()) == [f"{HEAD}.mp4", RECORD_NAME]
    assert [path.name for path in copy.parent.iterdir()] == ["episode_0"]
    plan = plan_rectification(good_intrinsics(camera=HEAD), (640, 480), OutputGeometry((640, 480)))
    assert result["cameras"] == [
        {
            "camera": HEAD,
            "role": "ego",
            "rectified": True,
            "frames": FRAMES,
            "source_size_wh": [640, 480],
            "size_wh": [640, 480],
            "field_of_view_deg": list(plan.field_of_view_deg),
            "calibration_file": HEAD_INTRINSICS,
            "calibration_source": "session",
            "notes": [],
        }
    ]
    video = cv2.VideoCapture(str(copy / f"{HEAD}.mp4"))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == FRAMES
    video.release()
    # The recorded session is exactly as it was.
    assert snapshot(output / "session_a") == before
    await tool.aclose()


async def test_a_copy_holds_the_videos_it_corrected_and_what_was_done_to_them_and_nothing_else_of_the_session(
    host, output
):
    session = output / "session_a"
    # What a session of a station with gloves keeps beside its takes: the operator's glove pair, the record
    # of the calibration files it froze, the wrist offsets, and the recorder's own records.
    for name in (*ARCHIVE_NAMES.values(), CALIBRATION_RECORD, WRIST_OFFSETS, "zarr.json"):
        (session / name).write_text("{}")
    (session / MANIFEST_DIR).mkdir()
    (session / MANIFEST_DIR / "episode_0.json").write_text("{}")
    tool = service(host)
    await tool.start({**BODY, "cameras": {HEAD: "ego", WRIST: "wrist_left"}})
    job = await finished(tool)
    assert job["state"] == DONE
    copies = output / "session_a_rectified"
    # The wrist camera has no lens file and is left as recorded: its video is not carried over either.
    assert sorted(path.relative_to(copies).as_posix() for path in copies.rglob("*")) == [
        "episode_0",
        f"episode_0/{HEAD}.mp4",
        f"episode_0/{RECORD_NAME}",
    ]
    # The record says what the folder is: each camera asked for, and what was or was not done to its video.
    record = json.loads((copies / "episode_0" / RECORD_NAME).read_text())
    assert sorted(record["cameras"]) == [HEAD, WRIST]
    assert (
        record["cameras"][HEAD]["rectified"] is True and record["cameras"][HEAD]["calibration_source"] == "session"
    )
    assert record["cameras"][WRIST] == {
        "rectified": False,
        "reason": f"neither the take's session nor the station holds {LEFT_WRIST_INTRINSICS}",
    }
    # Nothing in it names a place on this computer, the glove pair or its operator.
    written = (copies / "episode_0" / RECORD_NAME).read_text()
    assert str(output) not in written and ".mcal" not in written
    await tool.aclose()


async def test_the_copy_belongs_to_the_backend_and_its_outcome_is_read_by_whoever_asks_later(host, output):
    tool = service(host)
    # The request that started it is long answered, and nothing asks while it runs.
    await tool.start(BODY)
    await asyncio.wait_for(tool._job.task, 30)
    later = (await tool.overview())["job"]
    assert later["state"] == DONE and later["result"]["copy"] == "session_a_rectified/episode_0"
    # It stays until another copy takes its place.
    assert (await tool.overview())["job"] == later
    await tool.aclose()


async def test_the_copy_is_written_on_a_thread_of_its_own_and_never_on_the_event_loop(host):
    ran_on = []

    def written(episode, out, cameras, **options):
        ran_on.append(threading.current_thread())
        return {"cameras": {}}

    tool = service(host, written)
    await tool.start(BODY)
    await finished(tool)
    assert ran_on[0] is not threading.current_thread()
    assert ran_on[0].name.startswith("egocap-rectified-copy")
    await tool.aclose()


async def test_the_page_reads_which_frame_of_which_camera_is_being_written(host, output):
    held = Held(at=3)
    tool = service(host, held)
    reading = (await tool.start({**BODY, "cameras": {HEAD: "ego", WRIST: "wrist_left"}}))["job"]
    assert (reading["message"], reading["progress"], reading["camera"]) == (READING, 0.0, None)
    freeze(output / "session_a", LEFT_WRIST_INTRINSICS, good_record(camera=WRIST))
    await held.wait()
    job = tool.status()
    assert job["state"] == RUNNING and job["message"] == f"Writing {HEAD}: frame 2 of {FRAMES} (camera 1 of 2)"
    assert (job["camera"], job["frame"], job["frames"]) == (HEAD, 2, FRAMES)
    # Two cameras were asked for, and a third of the first is written.
    assert job["progress"] == pytest.approx(2 / FRAMES / 2)
    held.go.set()
    done = await finished(tool)
    assert done["state"] == DONE and [row["camera"] for row in done["result"]["cameras"]] == [HEAD, WRIST]
    await tool.aclose()


async def test_one_camera_alone_is_not_counted_and_a_video_without_a_frame_count_has_no_fraction(host):
    reported = threading.Event()
    go = threading.Event()

    def uncounted(episode, out, cameras, *, progress, **options):
        progress(HEAD, 5, 0)
        reported.set()
        assert go.wait(20)
        progress(HEAD, 9, 6)
        return {"cameras": {}}

    tool = service(host, uncounted)
    await tool.start(BODY)
    assert await asyncio.to_thread(reported.wait, 20)
    job = tool.status()
    assert (job["message"], job["progress"]) == (f"Writing {HEAD}: 5 frames", None)
    go.set()
    done = await finished(tool)
    # A container that declares fewer frames than it holds does not push the bar past whole.
    assert tool._fraction(tool._job) == 1.0 and done["state"] == DONE
    await tool.aclose()


# --- what is refused before a copy starts ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "status", "detail"),
    [
        ({"take": None}, 400, "take must be a path under the recording output"),
        ({"take": "  "}, 400, "take must be a path under the recording output"),
        ({"cameras": {}}, 400, "cameras must be an object of camera name to camera role, with at least one"),
        ({"cameras": [HEAD]}, 400, "cameras must be an object of camera name to camera role, with at least one"),
        ({"cameras": {HEAD: "nose"}}, 400, "each camera's role must be one of ego, wrist_left, wrist_right"),
        ({"cameras": {HEAD: None}}, 400, "each camera's role must be one of ego, wrist_left, wrist_right"),
        ({"cameras": {HEAD: "ego", WRIST: "ego"}}, 400, "each camera role may be given to one camera"),
        (
            {"cameras": {"../episode_1/head": "ego"}},
            400,
            "cameras must name each camera video of the take by its plain name",
        ),
        ({"cameras": {"": "ego"}}, 400, "cameras must name each camera video of the take by its plain name"),
        ({"cameras": {"..": "ego"}}, 400, "cameras must name each camera video of the take by its plain name"),
        ({"cameras": {"a\x00b": "ego"}}, 400, "cameras must name each camera video of the take by its plain name"),
        (
            {"cameras": {"c" * 256: "ego"}},
            400,
            "cameras must name each camera video of the take by its plain name",
        ),
        ({"geometry": None}, 400, "geometry must be an object"),
        (
            {"geometry": {**GEOMETRY, "output_size_wh": [641, 480]}},
            409,
            "the output size must be even in both directions, and 641x480 is not",
        ),
        (
            {"geometry": {**GEOMETRY, "oversample": 0}},
            409,
            "the oversample must be a whole number from 1 to 8",
        ),
        ({"encoder": "film"}, 400, "encoder must be one of opencv_mp4v, ffmpeg_h264, ffmpeg_h264_nvenc"),
        ({"encoder": None}, 400, "encoder must be one of opencv_mp4v, ffmpeg_h264, ffmpeg_h264_nvenc"),
        (
            {"quality": 12},
            409,
            "the video encoder 'opencv_mp4v' has no quality to set; leave the quality out, or choose ffmpeg_h264 "
            "or ffmpeg_h264_nvenc",
        ),
        (
            {"encoder": "ffmpeg_h264", "quality": 52},
            409,
            "the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video "
            "encoder 'ffmpeg_h264'",
        ),
        (
            # A stream few players take is what the software encoder writes at 0.
            {"encoder": "ffmpeg_h264", "quality": 0},
            409,
            "the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video "
            "encoder 'ffmpeg_h264'",
        ),
        (
            # A number that is whole only in value is not one as it is written.
            {"encoder": "ffmpeg_h264", "quality": 30.0},
            409,
            "the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video "
            "encoder 'ffmpeg_h264'",
        ),
        (
            {"encoder": "ffmpeg_h264", "quality": "30"},
            409,
            "the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video "
            "encoder 'ffmpeg_h264'",
        ),
        (
            {"encoder": "ffmpeg_h264_nvenc", "quality": 0},
            409,
            "the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video "
            "encoder 'ffmpeg_h264_nvenc'",
        ),
    ],
)
async def test_a_request_that_cannot_be_carried_out_is_refused_before_anything_is_looked_at(
    host, output, tmp_path, change, status, detail
):
    tool = service(host)
    before = holdings(tmp_path)
    await refused(tool.start({**BODY, **change}), status, detail)
    assert host.resolved == [] and tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    await tool.aclose()


def test_a_request_states_its_encoding_or_gets_the_one_a_station_records_with():
    plain = parse_copy_request({key: value for key, value in BODY.items() if key != "encoder"})
    assert (plain.encoder, plain.quality) == (DEFAULT_ENCODER, DEFAULT_QUALITY) == ("ffmpeg_h264", 12)
    # No oversample stated: each camera gets what its own reduction needs, as on the command line.
    assert plain.oversample_as_needed and plain.geometry.oversample == 1
    stated = parse_copy_request(
        {**BODY, "encoder": "ffmpeg_h264_nvenc", "quality": 30, "geometry": {**GEOMETRY, "oversample": 2}}
    )
    assert (stated.encoder, stated.quality) == ("ffmpeg_h264_nvenc", 30)
    assert not stated.oversample_as_needed and stated.geometry.oversample == 2
    assert parse_copy_request({**BODY, "quality": None}).quality is None


async def test_a_take_that_is_not_one_is_refused_in_the_take_resolvers_words(host, tmp_path):
    tool = service(host)
    before = holdings(tmp_path)
    await refused(tool.start({**BODY, "take": "session_a/episode_9"}), 404, "that is not a recorded take")
    await refused(tool.start({**BODY, "take": "../elsewhere"}), 400, "the take is outside the recording output")
    assert tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    # A refused start holds nothing: the next one is admitted.
    assert (await tool.start(BODY))["job"]["state"] == RUNNING
    await finished(tool)
    await tool.aclose()


# --- a station that left the recordings browser switched off ---------------------------------------------------


@pytest.mark.parametrize("switch", [None, "", "0", "no", "off"])
async def test_no_copy_is_started_on_a_station_whose_recordings_may_not_be_browsed(
    host, tmp_path, monkeypatch, switch
):
    if switch is None:
        monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED")
    else:
        monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", switch)
    tool = service(host)
    before = snapshot(tmp_path)
    await refused(tool.start(BODY), 403, BROWSING_OFF)
    # Whatever the request says: a request that could not be carried out anyway is told the same.
    await refused(tool.start({"take": None}), 403, BROWSING_OFF)
    assert host.resolved == [] and tool.status() == {"state": IDLE} and snapshot(tmp_path) == before
    overview = await tool.overview()
    # The page reads why from the copy's own state, which it reads when the tool opens.
    assert overview["browsing_off"] == BROWSING_OFF and overview["job"] == {"state": IDLE}
    await refused(tool.cancel(), 409, NO_COPY_RUNNING)
    assert BROWSING_OFF == (
        "recordings cannot be browsed on this station; whoever looks after it turns that on by setting "
        "EGOCAP_RECORDINGS_ENABLED=1 where the backend is started"
    )
    await tool.aclose()


@pytest.mark.parametrize("switch", ["1", "true", "YES"])
async def test_with_the_recordings_browser_switched_on_a_copy_is_started_and_the_overview_says_nothing_is_off(
    host, monkeypatch, switch
):
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", switch)
    tool = service(host)
    started = await tool.start(BODY)
    assert started["browsing_off"] is None and started["job"]["state"] == RUNNING
    assert (await finished(tool))["state"] == DONE
    await tool.aclose()


# --- one copy at a time, and never beside a take that is being recorded ------------------------------------------


async def test_a_copy_is_not_started_while_the_recorder_is_writing_a_take(host, tmp_path):
    tool = service(host)
    host.busy = BUSY
    before = holdings(tmp_path)
    await refused(tool.start(BODY), 409, BUSY)
    assert host.resolved == [] and tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    await tool.aclose()


async def test_a_take_that_starts_while_the_request_is_looking_for_its_take_is_refused_too(host, tmp_path):
    resolve = host.resolve_take

    def started_meanwhile(take, tool_name):
        host.busy = BUSY
        return resolve(take, tool_name)

    host.resolve_take = started_meanwhile
    tool = service(host)
    before = holdings(tmp_path)
    await refused(tool.start(BODY), 409, BUSY)
    assert tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    await tool.aclose()


async def test_only_one_copy_is_written_at_a_time(host, output):
    write_kept_take(output / "session_b" / "episode_0", {HEAD: 3})
    freeze(output / "session_b", HEAD_INTRINSICS, good_record(camera=HEAD))
    held = Held()
    tool = service(host, held)
    first = (await tool.start(BODY))["job"]
    await held.wait()
    await refused(tool.start({**BODY, "take": "session_b/episode_0"}), 409, COPY_RUNNING)
    # Two requests at once: the second is refused while the first is still looking for its take.
    assert tool.status()["id"] == first["id"] and not (output / "session_b_rectified").exists()
    held.go.set()
    assert (await finished(tool))["state"] == DONE
    # A finished copy is simply replaced by the next.
    second = (await tool.start({**BODY, "take": "session_b/episode_0"}))["job"]
    assert second["id"] != first["id"] and second["take"] == "session_b/episode_0"
    assert (await finished(tool))["result"]["copy"] == "session_b_rectified/episode_0"
    await tool.aclose()


async def test_a_second_request_is_refused_while_the_first_is_still_being_admitted(host):
    tool = service(host)
    both = await asyncio.gather(tool.start(BODY), tool.start(BODY), return_exceptions=True)
    refusals = [answer for answer in both if isinstance(answer, CalibrationRefusal)]
    assert len(refusals) == 1 and (refusals[0].status, refusals[0].detail) == (409, COPY_RUNNING)
    assert (await finished(tool))["state"] == DONE
    await tool.aclose()


async def test_a_take_that_starts_under_a_copy_holds_it_at_its_next_frame_until_the_recorder_is_idle(host, output):
    held = Held(at=2)
    tool = service(host, held)
    await tool.start(BODY)
    await held.wait()
    # A take starts. The copy is told at the watcher's next look, and waits where it reports its next frame.
    host.busy = BUSY
    await until(lambda: tool.status()["paused"], "the copy is marked as held")
    held.go.set()
    await until(lambda: tool.status()["frame"] == 2, "the frame under way is finished")
    paused = tool.status()
    assert (paused["state"], paused["message"], paused["paused"]) == (RUNNING, PAUSED, True)
    await asyncio.sleep(0.3)
    # Nothing more is written while the take lasts, and nothing has been published.
    assert tool.status()["frame"] == 2 and not (output / "session_a_rectified" / "episode_0").exists()
    host.busy = None
    done = await finished(tool)
    assert (done["state"], done["paused"]) == (DONE, False)
    assert done["result"]["cameras"][0]["frames"] == FRAMES
    await tool.aclose()


async def test_a_copy_held_for_a_take_can_be_cancelled_and_leaves_nothing(host, tmp_path):
    held = Held(at=2)
    tool = service(host, held)
    before = holdings(tmp_path)
    await tool.start(BODY)
    await held.wait()
    host.busy = BUSY
    await until(lambda: tool.status()["paused"], "the copy is marked as held")
    held.go.set()
    await until(lambda: tool.status()["frame"] == 2, "the frame under way is finished")
    stopping = (await tool.cancel())["job"]
    assert (stopping["state"], stopping["message"], stopping["paused"]) == (RUNNING, STOPPING, False)
    job = await finished(tool)
    assert (job["state"], job["message"]) == (CANCELLED, NOTHING_WRITTEN)
    assert holdings(tmp_path) == before
    await tool.aclose()


# --- cancelling ------------------------------------------------------------------------------------------------


async def test_cancelling_a_copy_leaves_nothing_behind_and_the_take_as_it_was(host, output, tmp_path):
    held = Held(at=3)
    tool = service(host, held)
    before, session_before = holdings(tmp_path), snapshot(output / "session_a")
    await tool.start(BODY)
    await held.wait()
    # Two frames are written by now, into a staging directory beside where the copy would appear.
    staged = [path.name for path in (output / "session_a_rectified").iterdir()]
    assert len(staged) == 1 and staged[0].startswith(".episode_0.staging-")
    stopping = (await tool.cancel())["job"]
    assert (stopping["state"], stopping["message"]) == (RUNNING, STOPPING)
    # Until the worker has left, the job is running and no other copy starts.
    await refused(tool.start(BODY), 409, COPY_RUNNING)
    held.go.set()
    job = await finished(tool)

    assert (job["state"], job["message"]) == (CANCELLED, NOTHING_WRITTEN)
    assert "result" not in job and "error" not in job
    # Neither the copy, its staging directory, nor the directory made to hold them is left, and the recorded
    # session is exactly as it was, down to the times of its directories.
    assert not (output / "session_a_rectified").exists() and holdings(tmp_path) == before
    assert snapshot(output / "session_a") == session_before
    # There is nothing left to cancel, and the take can be copied afresh.
    await refused(tool.cancel(), 409, NO_COPY_RUNNING)
    await tool.start(BODY)
    assert (await finished(tool))["state"] == DONE
    await tool.aclose()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the real ffmpeg encoder")
async def test_cancelling_a_copy_written_by_the_real_h264_encoder_leaves_nothing_behind(host, output, tmp_path):
    held = Held(at=3)
    tool = service(host, held)
    before = holdings(tmp_path)
    started = await tool.start({**BODY, "encoder": "ffmpeg_h264", "quality": 30})
    assert (started["job"]["encoder"], started["job"]["quality"]) == ("ffmpeg_h264", 30)
    await held.wait()
    await tool.cancel()
    held.go.set()
    assert (await finished(tool))["state"] == CANCELLED
    assert holdings(tmp_path) == before
    await tool.aclose()


async def test_a_copy_that_ends_before_the_frame_a_test_holds_it_at_says_why_at_once(host, monkeypatch):
    # What an ffmpeg without the encoder makes of a copy: refused by the library before a frame is written.
    monkeypatch.setattr(rectify_take, "_ffmpeg_encoders", lambda program: frozenset({"mpeg4"}))
    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    held = Held(at=3)
    tool = service(host, held)
    await tool.start({**BODY, "encoder": "ffmpeg_h264", "quality": 30})
    started = time.monotonic()
    with pytest.raises(AssertionError, match="the copy was over before it wrote frame 3: .*needs the libx264"):
        await held.wait()
    assert time.monotonic() - started < 10
    assert (await finished(tool))["state"] == FAILED
    await tool.aclose()


async def test_there_is_nothing_to_cancel_before_a_copy_or_after_one_has_ended(host):
    tool = service(host)
    await refused(tool.cancel(), 409, NO_COPY_RUNNING)
    await tool.start(BODY)
    done = await finished(tool)
    await refused(tool.cancel(), 409, NO_COPY_RUNNING)
    # The outcome stays to be read.
    assert tool.status() == done and done["state"] == DONE
    await tool.aclose()


async def test_a_writer_that_fails_as_a_cancelled_copy_is_closed_is_that_cancel_and_not_a_failure(host):
    reached = threading.Event()
    go = threading.Event()

    def fails_on_close(episode, out, cameras, *, progress, **options):
        reached.set()
        assert go.wait(20)
        try:
            progress(HEAD, 1, 6)
        except BaseException:
            raise RectifyTakeError(f"{HEAD}.mp4: the rectified video could not be written") from None
        raise AssertionError("the copy was not told to stop")

    tool = service(host, fails_on_close)
    await tool.start(BODY)
    assert await asyncio.to_thread(reached.wait, 20)
    await tool.cancel()
    go.set()
    job = await finished(tool)
    assert (job["state"], job["message"]) == (CANCELLED, NOTHING_WRITTEN)
    await tool.aclose()


async def test_stopping_the_application_stops_the_copy_which_removes_what_it_made(host, tmp_path):
    held = Held(at=3)
    tool = service(host, held)
    before = holdings(tmp_path)
    await tool.start(BODY)
    await held.wait()
    closing = asyncio.ensure_future(tool.aclose())
    await asyncio.sleep(0.05)
    held.go.set()
    await closing
    assert tool.status()["state"] == CANCELLED and holdings(tmp_path) == before
    # An application that stops with no copy, or with one that has ended, has nothing to wait for.
    await service(host).aclose()


# --- how a copy can end other than whole ----------------------------------------------------------------------


async def test_what_the_library_refuses_is_the_jobs_failure_in_the_librarys_sentence_and_nothing_is_left(
    host, output, tmp_path
):
    tool = service(host)
    await tool.start(BODY)
    assert (await finished(tool))["state"] == DONE
    before = holdings(tmp_path)
    # A copy is never replaced.
    await tool.start(BODY)
    job = await finished(tool)
    assert job["state"] == FAILED and "result" not in job
    assert job["error"] == job["message"] == "episode_0 already exists; a rectified episode is never replaced"
    assert holdings(tmp_path) == before
    await tool.aclose()


async def test_a_take_none_of_whose_cameras_can_be_corrected_fails_with_each_cameras_reason(
    host, output, tmp_path
):
    (output / "session_a" / HEAD_INTRINSICS).unlink()
    tool = service(host)
    before = holdings(tmp_path)
    await tool.start(BODY)
    job = await finished(tool)
    assert job["state"] == FAILED
    assert job["error"] == (
        f"no camera video could be rectified ({HEAD}: neither the take's session nor the station holds "
        f"{HEAD_INTRINSICS}; {WRIST}: no camera role was given for this video)"
    )
    assert holdings(tmp_path) == before and str(tmp_path) not in job["error"]
    await tool.aclose()


async def test_a_session_lens_file_in_a_newer_layout_is_refused_in_a_sentence_and_the_stations_does_not_stand_in(
    host, output, tmp_path
):
    # The take's own file is there, in a layout this build does not read; the station holds one it does read.
    freeze(output / "session_a", HEAD_INTRINSICS, good_record(camera=HEAD, schema_version=2))
    freeze(host.directory, HEAD_INTRINSICS, good_record(camera=HEAD))
    tool = service(host)
    before = holdings(tmp_path)
    await tool.start(BODY)
    job = await finished(tool)
    assert job["state"] == FAILED
    assert job["error"] == (
        f"no camera video could be rectified ({HEAD}: {HEAD_INTRINSICS} is written in layout 2, and this "
        f"software reads up to layout 1: update the software, or calibrate again with this one; {WRIST}: no "
        "camera role was given for this video)"
    )
    assert holdings(tmp_path) == before
    await tool.aclose()


async def test_a_copy_that_dies_of_anything_else_says_so_without_its_cause(host, caplog):
    def dies(episode, out, cameras, **options):
        raise RuntimeError(f"cannot write {out}")

    tool = service(host, dies)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.rectified_copy"):
        await tool.start(BODY)
        job = await finished(tool)
    assert (job["state"], job["error"]) == (FAILED, COPY_FAILED)
    # The cause is in the log, with the path the page is never shown.
    assert "A corrected copy of a take failed" in caplog.text and "cannot write" in caplog.text
    await tool.aclose()


async def test_a_copy_whose_recorder_cannot_be_watched_is_stopped_and_fails_leaving_nothing(
    host, tmp_path, caplog
):
    held = Held(at=2)
    tool = service(host, held)
    before = holdings(tmp_path)
    await tool.start(BODY)
    await held.wait()

    def unreadable():
        raise RuntimeError("the recorder's state is gone")

    host.take_in_progress = unreadable
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.rectified_copy"):
        await until(lambda: tool._job.stop.is_set(), "the copy is told to stop")
        held.go.set()
        job = await finished(tool)
    # Never run on unheld: a copy that cannot be held for a take is ended.
    assert (job["state"], job["error"], job["message"]) == (FAILED, COPY_FAILED, COPY_FAILED)
    assert "The recorder could not be watched" in caplog.text and holdings(tmp_path) == before
    await tool.aclose()


async def test_a_writer_that_fails_after_the_recorder_could_not_be_watched_is_still_that_failure(host):
    reached = threading.Event()
    go = threading.Event()

    def fails_on_close(episode, out, cameras, *, progress, **options):
        reached.set()
        assert go.wait(20)
        try:
            progress(HEAD, 1, 6)
        except BaseException:
            raise RectifyTakeError(f"{HEAD}.mp4: the rectified video could not be written") from None
        raise AssertionError("the copy was not told to stop")

    tool = service(host, fails_on_close)
    await tool.start(BODY)
    assert await asyncio.to_thread(reached.wait, 20)

    def unreadable():
        raise RuntimeError("the recorder's state is gone")

    host.take_in_progress = unreadable
    await until(lambda: tool._job.stop.is_set(), "the copy is told to stop")
    go.set()
    job = await finished(tool)
    assert (job["state"], job["error"]) == (FAILED, COPY_FAILED)
    await tool.aclose()


# --- what the outcome says of each camera ------------------------------------------------------------------------


async def test_the_outcome_says_of_every_camera_asked_for_what_became_of_it(host, output):
    # The station's head calibration is another by now, and it alone holds the wrist camera's.
    freeze(host.directory, HEAD_INTRINSICS, good_record(K=camera_matrix(505.0, 318.0, 242.0).tolist()))
    freeze(host.directory, LEFT_WRIST_INTRINSICS, good_record())
    tool = service(host)
    small = {**GEOMETRY, "output_size_wh": [160, 120], "balance": 1.0, "allow_border": True}
    await tool.start(
        {**BODY, "cameras": {HEAD: "ego", WRIST: "wrist_left", "side_camera": "wrist_right"}, "geometry": small}
    )
    job = await finished(tool)
    head, wrist, side = job["result"]["cameras"]
    assert (head["calibration_source"], wrist["calibration_source"]) == ("session", "station")
    record = json.loads((output / "session_a_rectified" / "episode_0" / RECORD_NAME).read_text())["cameras"]
    width, height = record[HEAD]["table_size_wh"]
    assert head["size_wh"] == [160, 120] and record[HEAD]["oversample"] > 1
    # The library's own sentences, as the command line prints them.
    assert head["notes"][0] == (
        f"the station's {HEAD_INTRINSICS} is another calibration by now; the take's own was used"
    )
    assert head["notes"][1].endswith("of the picture has no source pixel and is black")
    assert head["notes"][2] == (
        f"corrected at {width}x{height}, an oversample of {record[HEAD]['oversample']}, then box-filtered down "
        "to the output size"
    )
    assert wrist["notes"][0] == (
        f"the take's session holds no {LEFT_WRIST_INTRINSICS}, so the station's was used as it is now, which may "
        "not be the calibration the take was recorded under"
    )
    # A name the take has no video of is said, or a slip in a name would pass unnoticed.
    assert side == {"camera": "side_camera", "role": "wrist_right", "rectified": False, "reason": NO_VIDEO}
    await tool.aclose()


async def test_a_camera_the_library_leaves_out_is_listed_with_the_librarys_reason(host, output):
    tool = service(host)
    await tool.start({**BODY, "cameras": {HEAD: "ego", WRIST: "wrist_left"}})
    job = await finished(tool)
    head, wrist = job["result"]["cameras"]
    assert head["rectified"] is True
    assert wrist == {
        "camera": WRIST,
        "role": "wrist_left",
        "rectified": False,
        "reason": f"neither the take's session nor the station holds {LEFT_WRIST_INTRINSICS}",
    }
    await tool.aclose()


# --- what a copy can be asked for -----------------------------------------------------------------------------


def test_the_options_list_each_encoder_with_its_qualities_and_why_it_cannot_be_used_here(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda program: None)
    options = copy_options()
    missing = "the video encoder '{}' needs ffmpeg, which was not found"
    assert options["encoders"] == [
        {"name": "opencv_mp4v", "quality": None, "problem": None},
        {
            "name": "ffmpeg_h264",
            "quality": {"min": 1, "max": 51, "default": 12},
            "problem": missing.format("ffmpeg_h264"),
        },
        {
            "name": "ffmpeg_h264_nvenc",
            "quality": {"min": 1, "max": 51, "default": 12},
            "problem": missing.format("ffmpeg_h264_nvenc"),
        },
    ]
    assert options["encoder"] == "ffmpeg_h264"
    # The picture a copy gets when nothing is chosen is the command line's, with the oversample left to need.
    assert options["geometry"] == {
        "output_size_wh": [640, 480],
        "balance": 0.0,
        "fov_scale": 1.0,
        "allow_border": False,
        "K": None,
        "oversample": None,
    }
    # An ffmpeg that is there is asked which encoders it has, and one it lacks is said to be missing from it.
    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    monkeypatch.setattr(rectify_take, "_ffmpeg_encoders", lambda program: frozenset({"libx264", "mpeg4"}))
    assert [encoder["problem"] for encoder in copy_options()["encoders"]] == [
        None,
        None,
        "the video encoder 'ffmpeg_h264_nvenc' needs the h264_nvenc encoder, which the ffmpeg on this computer "
        "does not have",
    ]


def test_the_sentences_an_operator_is_shown_name_no_directory():
    for sentence in (COPY_RUNNING, NO_COPY_RUNNING, COPY_FAILED, NO_VIDEO, PAUSED, NOTHING_WRITTEN):
        assert "/" not in sentence
    assert rectified_copy._TOOL == "rectification"
    # What the guide says of how soon a copy is held for a take, and how long a stopping backend waits for it.
    assert (rectified_copy._WATCH_SECONDS, rectified_copy._STOP_SECONDS) == (0.25, 5.0)


# --- where a copy may land ------------------------------------------------------------------------------------

BY_HAND = "use the rectify command, which can be told where to write"


async def test_a_take_that_lies_directly_in_the_recording_output_is_refused_and_nothing_is_written_beside_it(
    host, output, tmp_path
):
    # A kept take with no session folder around it: its copy would go beside the recording output itself.
    write_kept_take(output / "episode_7", {HEAD: 3}, marked=False)
    freeze(output, HEAD_INTRINSICS, good_record(camera=HEAD))
    tool = service(host)
    before = holdings(tmp_path)
    refusal = await refused(tool.start({**BODY, "take": "episode_7"}), 409)
    assert refusal.detail == (
        "this take lies directly in the recording output and not in a session's folder, so there is no place "
        "beside a session for its copy; the rectify command can be told where to write one"
    )
    assert tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    assert not (tmp_path / "recordings_rectified").exists()
    await tool.aclose()


@pytest.mark.parametrize("leads_to", ["another recorded session", "a folder outside the output", "nowhere"])
async def test_a_copys_folder_that_is_a_link_is_refused_wherever_it_leads_and_nothing_is_written(
    host, output, tmp_path, leads_to
):
    write_kept_take(output / "session_b" / "episode_0", {HEAD: 3})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = {
        "another recorded session": output / "session_b",
        "a folder outside the output": elsewhere,
        "nowhere": output / "session_gone",
    }[leads_to]
    (output / "session_a_rectified").symlink_to(target)
    tool = service(host)
    before = holdings(tmp_path)
    refusal = await refused(tool.start(BODY), 409)
    assert refusal.detail == (
        "session_a_rectified is a link, and a corrected copy is written only into a folder of the recording "
        f"output itself; remove the link, or {BY_HAND}"
    )
    assert tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    assert not (output / "session_gone").exists() and list(elsewhere.iterdir()) == []
    await tool.aclose()


async def test_a_copys_folder_that_is_itself_a_recorded_session_is_refused(host, output, tmp_path):
    # A session somebody named as a copy's folder is named: it carries the recorder's mark.
    write_kept_take(output / "session_a_rectified" / "episode_5", {HEAD: 3})
    tool = service(host)
    before = holdings(tmp_path)
    refusal = await refused(tool.start(BODY), 409)
    assert refusal.detail == (
        f"session_a_rectified is a recorded session, and a corrected copy is never written into one; {BY_HAND}"
    )
    assert holdings(tmp_path) == before
    await tool.aclose()


async def test_a_copy_that_would_land_outside_the_recording_output_is_refused(host, output, tmp_path):
    # A take the resolver hands over from beyond the output, as no resolver should: the place is checked by itself.
    stray = write_kept_take(tmp_path / "beyond" / "session_z" / "episode_0", {HEAD: 3})
    host.resolve_take = lambda take, tool_name: stray.resolve()
    tool = service(host)
    before = holdings(tmp_path)
    refusal = await refused(tool.start(BODY), 409)
    assert refusal.detail == (
        "the corrected copy of this take would land outside the recording output, where none is written from the "
        "page; the rectify command can be told where to write one"
    )
    assert holdings(tmp_path) == before
    await tool.aclose()


def test_the_place_of_a_copy_is_the_librarys_default_place_when_nothing_stands_against_it(output):
    episode = (output / TAKE).resolve()
    place = rectified_copy.copy_place(episode, output)
    assert place == output.resolve() / "session_a_rectified" / "episode_0"
    # A folder of copies that is there already, as after an earlier copy of another take, is where the next goes.
    (output / "session_a_rectified").mkdir()
    assert rectified_copy.copy_place(episode, output) == place


# --- room on the recordings disk ------------------------------------------------------------------------------


async def test_no_copy_is_started_on_a_disk_with_less_room_than_a_take_needs(host, tmp_path):
    asked = []

    def free(path):
        asked.append(path)
        return 10 * 1024**3 - 1

    tool = service(host, free_bytes=free)
    before = holdings(tmp_path)
    refusal = await refused(tool.start(BODY), 409)
    assert refusal.detail == (
        "the recordings disk has too little room for a take (10.0 GB free; 10 GB needed), so no corrected copy "
        "is written; free some space first"
    )
    # The disk that is asked about is the one the recordings are on. The floor is the station checklist's, and
    # so are the figures: the words its own item fails with for the same disk.
    assert asked == [host.output_root] and setup_checks.MIN_FREE_BYTES == 10 * 1024**3
    assert rectified_copy.short_of_room is setup_checks.short_of_room
    item = setup_checks._disk_item(host.output_root, free, setup_checks.MIN_FREE_BYTES)
    assert (item.status, item.detail) == (setup_checks.FAIL, "10.0 GB free; 10 GB needed")
    assert tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    # With exactly the room a take needs, a copy starts.
    roomy = service(host, free_bytes=lambda path: 10 * 1024**3)
    await roomy.start(BODY)
    assert (await finished(roomy))["state"] == DONE
    await tool.aclose()
    await roomy.aclose()


async def test_a_copy_stops_and_leaves_nothing_when_the_disk_falls_under_the_room_a_take_needs(host, tmp_path):
    room = {"free": ROOMY}
    held = Held(at=2)
    tool = service(host, held, free_bytes=lambda path: room["free"], disk_seconds=0.0)
    before = holdings(tmp_path)
    await tool.start(BODY)
    await held.wait()
    room["free"] = 3 * 1024**3
    held.go.set()
    job = await finished(tool)
    assert job["state"] == FAILED and job["frame"] == 2
    assert (
        job["error"]
        == job["message"]
        == (
            "the recordings disk has too little room for a take (3.0 GB free; 10 GB needed), so the copy was "
            "stopped and nothing was written; free some space and write the copy again"
        )
    )
    assert holdings(tmp_path) == before
    await tool.aclose()


async def test_the_disk_is_looked_at_no_more_than_once_a_second_while_a_copy_is_written(host):
    looks = []
    tool = service(host, free_bytes=lambda path: looks.append(path) or ROOMY)
    await tool.start(BODY)
    assert (await finished(tool))["state"] == DONE
    # Once before it starts and once at its first frame: the six frames of this copy take far less than a second.
    assert len(looks) == 2 and rectified_copy._DISK_SECONDS == 1.0
    await tool.aclose()


@pytest.mark.parametrize("when", ["before it starts", "while it is written"])
async def test_a_disk_whose_room_cannot_be_read_is_a_sentence_and_no_copy_is_written(host, tmp_path, caplog, when):
    state = {"fails": when == "before it starts"}

    def free(path):
        if state["fails"]:
            raise OSError(5, "Input/output error", str(path))
        return ROOMY

    held = Held(at=2)
    tool = service(host, held, free_bytes=free, disk_seconds=0.0)
    before = holdings(tmp_path)
    unread = "how much room the recordings disk has could not be read"
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.rectified_copy"):
        if when == "before it starts":
            refusal = await refused(tool.start(BODY), 409)
            assert refusal.detail == f"{unread}, so no corrected copy is written; see the backend log"
        else:
            await tool.start(BODY)
            await held.wait()
            state["fails"] = True
            held.go.set()
            job = await finished(tool)
            assert job["state"] == FAILED
            assert (
                job["error"] == f"{unread}, so the copy was stopped and nothing was written; see the backend log"
            )
    assert holdings(tmp_path) == before and "Input/output error" in caplog.text
    await tool.aclose()


# --- a take that is about to start ----------------------------------------------------------------------------


async def test_the_recorders_start_holds_a_running_copy_at_once_without_waiting_for_the_next_look(host, tmp_path):
    held = Held(at=2)
    # A watcher that looks once and then not again for an hour: only the recorder's own word can hold the copy.
    tool = service(host, held, watch_seconds=3600.0)
    before = holdings(tmp_path)
    await tool.start(BODY)
    await held.wait()
    tool.hold_for_a_take()
    paused = tool.status()
    assert (paused["state"], paused["paused"], paused["message"]) == (RUNNING, True, PAUSED)
    held.go.set()
    await until(lambda: tool.status()["frame"] == 2, "the frame under way is finished")
    await asyncio.sleep(0.3)
    # Not one more frame is handed to the encoder.
    assert tool.status()["frame"] == 2
    await tool.cancel()
    assert (await finished(tool))["state"] == CANCELLED and holdings(tmp_path) == before
    await tool.aclose()


async def test_a_take_that_starts_before_the_first_plan_holds_the_copy_before_any_plan_is_made(
    host, tmp_path, monkeypatch
):
    plans, real_plan = [], rectify_take.plan_for_video

    def planning(*args, **kwargs):
        plans.append(args)
        return real_plan(*args, **kwargs)

    monkeypatch.setattr(rectify_take, "plan_for_video", planning)
    entered, go = threading.Event(), threading.Event()

    def slow_to_begin(episode, out, cameras, **options):
        # The copy's thread is running and has not looked at a camera yet.
        entered.set()
        assert go.wait(20)
        return rectify_episode(episode, out, cameras, **options)

    tool = service(host, slow_to_begin, watch_seconds=3600.0)
    before = holdings(tmp_path)
    await tool.start(BODY)
    assert await asyncio.to_thread(entered.wait, 20)
    tool.hold_for_a_take()
    go.set()
    await asyncio.sleep(0.5)
    try:
        # Held with no plan made: planning is the heaviest single piece of the copy, and the take has the computer.
        paused = tool.status()
        assert (paused["state"], paused["paused"]) == (RUNNING, True) and plans == []
    finally:
        # A copy left held would keep its worker, and with it the test run, alive.
        await tool.cancel()
    assert (await finished(tool))["state"] == CANCELLED and holdings(tmp_path) == before and plans == []
    await tool.aclose()


async def test_a_start_that_came_to_nothing_lets_the_copy_go_on_at_the_watchers_next_look(host):
    held = Held(at=2)
    tool = service(host, held)
    await tool.start(BODY)
    await held.wait()
    # The recorder said a take was about to start, and then none did: it is idle at the next look.
    tool.hold_for_a_take()
    held.go.set()
    job = await finished(tool)
    assert (job["state"], job["paused"]) == (DONE, False)
    await tool.aclose()


async def test_the_recorders_start_is_nothing_to_a_service_without_a_running_copy(host):
    tool = service(host)
    tool.hold_for_a_take()
    assert tool.status() == {"state": IDLE}
    await tool.start(BODY)
    done = await finished(tool)
    tool.hold_for_a_take()
    # A copy that has ended is not marked as held.
    assert tool.status() == done and done["paused"] is False
    await tool.aclose()


async def test_a_recorder_whose_state_cannot_be_read_at_a_start_is_a_sentence_and_the_next_start_is_admitted(
    host, tmp_path, caplog
):
    def unreadable():
        raise RuntimeError("the recorder's state cannot be read")

    look, host.take_in_progress = host.take_in_progress, unreadable
    tool = service(host)
    before = holdings(tmp_path)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.rectified_copy"):
        refusal = await refused(tool.start(BODY), 503)
    assert refusal.detail == (
        "whether a take is being recorded could not be read, so no corrected copy is started; try again, and see "
        "the backend log if it stays so"
    )
    assert "the recorder's state cannot be read" in caplog.text
    assert tool.status() == {"state": IDLE} and holdings(tmp_path) == before
    # The refusal held nothing back: once the recorder can be read, a copy starts.
    host.take_in_progress = look
    await tool.start(BODY)
    assert (await finished(tool))["state"] == DONE
    await tool.aclose()


# --- what a take's video claims -------------------------------------------------------------------------------


async def test_the_library_is_told_the_largest_picture_a_video_may_declare_and_where_the_copy_goes(host, output):
    asked = []

    def rectify(episode, out, cameras, **options):
        asked.append((out, options["max_source_pixels"], options["encoder_threads"]))
        return rectify_episode(episode, out, cameras, **options)

    tool = service(host, rectify)
    await tool.start(BODY)
    assert (await finished(tool))["state"] == DONE
    # The planner's own largest picture, 4096 pixels a side, is the most a video may declare; and the encoder
    # is held to half the processor's cores, so that the other half is free for a take that starts.
    half = max(1, (os.cpu_count() or 2) // 2)
    assert asked == [(output.resolve() / "session_a_rectified" / "episode_0", 4096 * 4096, half)]
    assert rectified_copy.MAX_PICTURE_PIXELS == 4096 * 4096 and rectified_copy.ENCODER_THREADS == half
    await tool.aclose()


def test_the_sentences_of_a_refused_place_a_full_disk_and_an_unread_recorder_name_no_directory():
    for sentence in (
        rectified_copy.TAKE_IN_NO_SESSION,
        rectified_copy.COPY_OUTSIDE_OUTPUT,
        rectified_copy.RECORDER_UNREADABLE,
        rectified_copy.DISK_UNREADABLE,
    ):
        assert "/" not in sentence and "\\" not in sentence
