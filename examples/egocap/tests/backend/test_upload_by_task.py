# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Uploaded takes are filed by task and then by session: the segment a task becomes, where a session's own
files go when its takes have several tasks, what a corrected task leaves behind, and what a station that
uploaded before takes were filed by task does with the records it kept."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from egocap_web import upload_plan as plan
from egocap_web.upload_ledger import LEDGER_DIR
from tests.backend.upload_fakes import FILED, FOLDERS, TASK, Station, add_take, make_session
from tests.support.s3_stand_in import StandIn

BUCKET = "example-bucket"
KEPT, ALIGNED, ASIDE = FOLDERS["kept_folder"], FOLDERS["aligned_folder"], FOLDERS["flagged_folder"]


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


def _upload(station: Station) -> None:
    station.service.upload_now()
    station.service.round()


def _puts(station: Station) -> list[str]:
    """The name of every object sent so far, in order, leaving out the connection test's."""
    sent = [path for method, path, _headers in station.store.requests if method == "PUT"]
    return [path.split(f"/{BUCKET}/", 1)[-1].split("?")[0] for path in sent if "/.upload-check/" not in path]


def _stored(station: Station, name: str) -> dict:
    return json.loads(station.store.objects[(BUCKET, name)])


def _ledger_file(station: Station, session: Path) -> Path:
    return station.out / LEDGER_DIR / f"{session.name}.json"


# --- the segment a task becomes ---------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["stack_blocks", "Stack-Blocks.v2", "a", "x" * 80])
def test_a_task_that_is_already_one_plain_segment_is_its_own_folder(task: str):
    assert plan.task_segment(task) == task


@pytest.mark.parametrize(
    ("task", "segment"),
    [
        (TASK, FILED),
        ("stack blocks", "stack_blocks-b90039f2"),
        ("  stack_blocks  ", "stack_blocks"),
        ("../../etc", "etc-74ccf3c5"),
        (".upload-records", "upload-records-7b5efaae"),
        ("a/b\\c\x00d\ne", "a_b_c_d_e-55a172f8"),
    ],
)
def test_any_other_task_is_cleaned_and_ends_with_digits_of_its_own_digest(task: str, segment: str):
    assert plan.task_segment(task) == segment


@pytest.mark.parametrize("task", ["", "   ", "\t\n", None, 7, ["stack_blocks"]])
def test_a_take_with_no_usable_task_is_filed_under_one_fixed_folder(task: object):
    assert plan.task_segment(task) == plan.NO_TASK == "_no_task"


def test_no_segment_is_hidden_relative_or_long_and_no_task_can_claim_the_folder_of_none():
    tasks = [".hidden", "_no_task", "-rf", "..", "a/../b", "été", "タスク", "x" * 5000, "\ud800"]
    for task in tasks:
        segment = plan.task_segment(task)
        assert plan.is_plain_name(segment) and segment.isascii() and len(segment) <= 89, task
        assert segment[0] not in "._-" or segment == plan.NO_TASK, task
    assert plan.task_segment("_no_task") != plan.NO_TASK


def test_two_tasks_that_clean_to_the_same_words_are_two_folders():
    alike = ["stack blocks", "stack_blocks", "stack  blocks", "stack blocks.", "Stack blocks", "stack/blocks"]
    assert len({plan.task_segment(task) for task in alike}) == len(alike)
    # Cut to the same beginning, and told apart by the digits.
    assert plan.task_segment("x" * 200) != plan.task_segment("x" * 201)
    # A task typed like another's segment does not land in that segment.
    assert plan.task_segment(plan.task_segment("stack blocks")) != plan.task_segment("stack blocks")


def test_a_take_is_planned_under_the_task_the_days_report_shows_for_it(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept", task="stack_blocks")
    add_take(session, 1, "kept", task="stack_blocks")
    add_take(session, 2, "quarantined", task="")
    # Corrected at End of day: written into the take, while its record keeps what it was started with.
    stamp = session / "episode_1" / "zarr.json"
    held = json.loads(stamp.read_text())
    held["attributes"]["task_description"] = "sort_cups"
    stamp.write_text(json.dumps(held))
    batch = plan.plan_batch(tmp_path.resolve(), tmp_path.resolve() / session.name)
    assert [take.task for take in batch.takes] == ["stack_blocks", "sort_cups", "_no_task"]


# --- where the takes and the files beside them go ---------------------------------------------------------------


def test_takes_of_several_tasks_in_one_session_each_go_under_their_task_with_the_sessions_files(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks", aligned=True)
    add_take(session, 1, "kept", task="sort_cups")
    add_take(session, 2, "flagged", task="sort_cups")
    add_take(session, 3, "quarantined", task="stack_blocks")
    (session / "head_camera_intrinsics.json").write_text("{}")
    (session / ".recording" / "calibration_assets.json").write_text(
        json.dumps({"head_camera_intrinsics.json": "d"})
    )
    station.set_up()
    _upload(station)
    name = session.name
    take = ["head.mp4", "pico/c/0", "zarr.json"]
    beside = ["config.yaml", "head_camera_intrinsics.json"]
    assert station.sent() == sorted(
        [
            f"{KEPT}/.upload-records/{name}.batch.json",
            f"{KEPT}/.upload-records/stack_blocks/{name}/episode_0.json",
            f"{KEPT}/.upload-records/sort_cups/{name}/episode_1.json",
            *(f"{KEPT}/stack_blocks/{name}/{file}" for file in beside),
            *(f"{KEPT}/sort_cups/{name}/{file}" for file in beside),
            *(f"{KEPT}/stack_blocks/{name}/episode_0/{file}" for file in take),
            *(f"{KEPT}/sort_cups/{name}/episode_1/{file}" for file in take),
            f"{ALIGNED}/.upload-records/{name}.batch.json",
            f"{ALIGNED}/.upload-records/stack_blocks/{name}/episode_0.json",
            f"{ALIGNED}/stack_blocks/{name}/config.yaml",
            *(f"{ALIGNED}/stack_blocks/{name}/episode_0/{file}" for file in take),
            f"{ASIDE}/.upload-records/{name}.batch.json",
            f"{ASIDE}/.upload-records/sort_cups/{name}/episode_2.json",
            f"{ASIDE}/.upload-records/stack_blocks/_quarantine/{name}/episode_3.json",
            *(f"{ASIDE}/sort_cups/{name}/{file}" for file in beside),
            *(f"{ASIDE}/sort_cups/{name}/episode_2/{file}" for file in take),
            f"{ASIDE}/stack_blocks/_quarantine/{name}/config.yaml",
            f"{ASIDE}/stack_blocks/_quarantine/{name}/zarr.json",
            *(f"{ASIDE}/stack_blocks/_quarantine/{name}/episode_3/{file}" for file in take),
        ]
    )
    assert station.state() == "up_to_date"
    # Each record says where its take is, and the batch's says so of every take with the task's folder.
    one = _stored(station, f"{KEPT}/.upload-records/sort_cups/{name}/episode_1.json")
    assert one["take"] == f"sort_cups/{name}/episode_1"
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert [(take["take"], take["task"]) for take in whole["uploaded"]] == [
        (f"stack_blocks/_quarantine/{name}/episode_3", "stack_blocks"),
        (f"stack_blocks/{name}/episode_0", "stack_blocks"),
        (f"sort_cups/{name}/episode_1", "sort_cups"),
        (f"sort_cups/{name}/episode_2", "sort_cups"),
    ]
    assert all("superseded" not in take for take in whole["uploaded"])
    assert set(whole["uploaded"][1]["aligned_copy"]) == {"files", "bytes", "record_sha256"}
    # Nothing is sent a second time, by this run or the next.
    before = len(station.store.requests)
    _upload(station)
    station.service = station.new_service()
    _upload(station)
    assert len(station.store.requests) == before and station.state() == "up_to_date"


def test_a_routed_take_is_filed_by_task_above_its_studio(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", studio="Kitchen", task="stack_blocks")
    station.set_up()
    _upload(station)
    assert f"{KEPT}/stack_blocks/Kitchen/20261127_081500/episode_0/head.mp4" in station.sent()
    assert f"{KEPT}/stack_blocks/Kitchen/20261127_081500/config.yaml" in station.sent()


def test_a_file_beside_the_takes_that_one_tasks_folder_lacks_is_owed_there_alone(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    add_take(session, 1, "kept", task="sort_cups")
    station.set_up()
    # The run ends after the takes: the files beside them reached neither folder.
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith("/config.yaml"))
    _upload(station)
    assert not [name for name in station.sent() if name.endswith("config.yaml")]
    ledger = station.service._ledger
    here = station.service._settings.destination_digest()
    assert not ledger.group_sent(session.name, f"kept:stack_blocks/{session.name}", here)
    _upload(station)
    _upload(station)
    assert [name for name in station.sent() if name.endswith("config.yaml")] == [
        f"{KEPT}/sort_cups/{session.name}/config.yaml",
        f"{KEPT}/stack_blocks/{session.name}/config.yaml",
    ]
    assert ledger.group_sent(session.name, f"kept:stack_blocks/{session.name}", here)
    assert ledger.group_sent(session.name, f"kept:sort_cups/{session.name}", here)
    assert station.state() == "up_to_date"


# --- a corrected task -------------------------------------------------------------------------------------------


def test_a_corrected_take_is_sent_again_under_its_new_task_and_the_record_names_the_copy_left_behind(
    station: Station,
):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks", aligned=True)
    add_take(session, 1, "kept", task="stack_blocks")
    station.set_up()
    _upload(station)
    name = session.name
    earlier = set(station.sent())
    station.correct_task(session, ["episode_0"], "sort_cups")
    _upload(station)
    _upload(station)
    assert station.state() == "up_to_date"
    # Under the new task: the take, its copy, their records and the session's files beside them.
    added = set(station.sent()) - earlier
    assert added == {
        f"{KEPT}/.upload-records/sort_cups/{name}/episode_0.json",
        f"{KEPT}/sort_cups/{name}/config.yaml",
        *(f"{KEPT}/sort_cups/{name}/episode_0/{file}" for file in ("head.mp4", "pico/c/0", "zarr.json")),
        f"{ALIGNED}/.upload-records/sort_cups/{name}/episode_0.json",
        f"{ALIGNED}/sort_cups/{name}/config.yaml",
        *(f"{ALIGNED}/sort_cups/{name}/episode_0/{file}" for file in ("head.mp4", "pico/c/0", "zarr.json")),
    }
    # Nothing was removed: the earlier copy is still under the task it was sent with.
    assert earlier <= set(station.sent())
    # The batch's record lists the take where it is now and names the copy that was left.
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert whole == _stored(station, f"{ALIGNED}/.upload-records/{name}.batch.json")
    corrected, other = whole["uploaded"]
    assert corrected["take"] == f"sort_cups/{name}/episode_0" and corrected["task"] == "sort_cups"
    assert corrected["superseded"] == [f"stack_blocks/{name}/episode_0"]
    assert corrected["aligned_copy"]["superseded"] == [f"stack_blocks/{name}/episode_0"]
    assert other["take"] == f"stack_blocks/{name}/episode_1" and "superseded" not in other
    # The station's own record says the same after a restart, and nothing more is sent.
    before = len(station.store.requests)
    station.service = station.new_service()
    _upload(station)
    assert len(station.store.requests) == before and station.state() == "up_to_date"
    assert station.service._ledger.earlier(
        name, "takes", f"{name}/episode_0", station.service._settings.destination_digest()
    ) == ["stack_blocks"]


def test_a_take_sent_again_under_the_same_task_supersedes_nothing(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    station.set_up()
    _upload(station)
    station.service.takes_changed(session, ["episode_0"])
    _upload(station)
    whole = _stored(station, f"{KEPT}/.upload-records/{session.name}.batch.json")
    assert "superseded" not in whole["uploaded"][0] and station.state() == "up_to_date"


def test_a_task_corrected_while_its_take_is_being_sent_is_not_recorded_under_the_old_task(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    add_take(session, 1, "kept", task="stack_blocks")
    station.set_up()

    def correct(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("/episode_0/head.mp4"):
            station.store.on_request = None
            station.correct_task(session, ["episode_0", "episode_1"], "sort_cups")

    station.store.on_request = correct
    _upload(station)
    _upload(station)
    ledger = station.service._ledger
    name = session.name
    assert station.state() == "up_to_date"
    # Neither the take that was on its way nor the one after it was called uploaded under the old task.
    assert not station.sent(f"{KEPT}/.upload-records/stack_blocks/")
    assert not station.sent(f"{KEPT}/stack_blocks/{name}/episode_1/")
    assert not station.sent(f"{KEPT}/stack_blocks/{name}/config.yaml")
    for index in (0, 1):
        assert ledger.entry(name, "takes", f"{name}/episode_{index}")["task"] == "sort_cups"
        assert f"{KEPT}/sort_cups/{name}/episode_{index}/head.mp4" in station.sent()
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert [take["take"] for take in whole["uploaded"]] == [f"sort_cups/{name}/episode_{n}" for n in (0, 1)]
    assert all("superseded" not in take for take in whole["uploaded"])


def test_a_task_corrected_just_as_the_takes_record_is_sent_names_the_copy_that_was_left(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    station.set_up()
    name = session.name

    def correct(method: str, path: str) -> None:
        if method == "PUT" and path.endswith(f"/.upload-records/stack_blocks/{name}/episode_0.json"):
            station.store.on_request = None
            station.correct_task(session, ["episode_0"], "sort_cups")

    station.store.on_request = correct
    _upload(station)
    _upload(station)
    assert station.state() == "up_to_date"
    # The take lies whole, with its record, under the task it had: the batch's record says so.
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert [take["take"] for take in whole["uploaded"]] == [f"sort_cups/{name}/episode_0"]
    assert whole["uploaded"][0]["superseded"] == [f"stack_blocks/{name}/episode_0"]


def test_a_take_part_way_under_one_task_is_sent_whole_under_the_task_it_is_corrected_to(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    station.set_up()
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith("/zarr.json"))
    _upload(station)
    name = session.name
    assert f"{KEPT}/stack_blocks/{name}/episode_0/head.mp4" in station.sent()
    # Corrected without a word to the uploader, as a tool run by hand does; a restart reads the task again.
    stamp = session / "episode_0" / "zarr.json"
    held = json.loads(stamp.read_text())
    held["attributes"]["task_description"] = "sort_cups"
    stamp.write_text(json.dumps(held))
    station.service = station.new_service()
    _upload(station)
    assert station.state() == "up_to_date"
    assert {f"{KEPT}/sort_cups/{name}/episode_0/{file}" for file in ("head.mp4", "pico/c/0", "zarr.json")} <= set(
        station.sent()
    )


# --- a station that uploaded before takes were filed by task ----------------------------------------------------


def _as_recorded_before(station: Station, session: Path, completed=None) -> dict:
    """Rewrite a batch's upload record into what a station kept before takes were filed by task, and move
    what the storage holds to the names it had then; returns the record. ``completed`` makes, from that
    record, what such a station kept of the batch's own record; without it none is kept."""
    path = _ledger_file(station, session)
    held = json.loads(path.read_text())
    for section in ("takes", "aligned"):
        for entry in held[section].values():
            del entry["task"]
    held["groups"] = {name.replace(f":{FILED}/", ":"): group for name, group in held["groups"].items()}
    held.pop("earlier")
    held.pop("complete", None)
    if completed:
        held["complete"] = completed(held)
    path.write_text(json.dumps(held))
    for bucket, name in list(station.store.objects):
        if f"/{FILED}/" in name:
            station.store.objects[(bucket, name.replace(f"/{FILED}/", "/"))] = station.store.objects.pop(
                (bucket, name)
            )
    return held


def test_takes_uploaded_before_are_neither_sent_again_nor_moved(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "flagged")
    station.set_up()
    _upload(station)
    _as_recorded_before(station, session)
    name = session.name
    before = len(_puts(station))
    station.service = station.new_service()
    _upload(station)
    _upload(station)
    assert station.state() == "up_to_date"
    # Only the batch's own record, which this rewriting dropped, is sent: it names the takes where they lie.
    assert set(_puts(station)[before:]) == {
        f"{folder}/.upload-records/{name}.batch.json" for folder in (KEPT, ALIGNED, ASIDE)
    }
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert whole["uploaded"] == [
        {
            "take": f"{name}/episode_{index}",
            "episode": f"{name}/episode_{index}",
            "outcome": outcome,
            "files": 3,
            "bytes": take["bytes"],
            "record_sha256": take["record_sha256"],
            **({"aligned_copy": take["aligned_copy"]} if index == 0 else {}),
        }
        for index, outcome, take in zip((0, 1), ("kept", "flagged"), whole["uploaded"])
    ]
    assert set(whole["uploaded"][0]["aligned_copy"]) == {"files", "bytes", "record_sha256"}
    assert not [sent for sent in station.sent() if f"/{FILED}/" in sent]
    # And once that record is noted, nothing at all.
    quiet = len(station.store.requests)
    station.service = station.new_service()
    _upload(station)
    assert len(station.store.requests) == quiet


def test_a_new_take_of_a_batch_uploaded_before_goes_under_its_task_beside_the_old_ones(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    _as_recorded_before(station, session)
    add_take(session, 1, "kept", task="stack_blocks")
    name = session.name
    station.service = station.new_service()
    _upload(station)
    _upload(station)
    assert station.state() == "up_to_date"
    assert f"{KEPT}/{name}/episode_0/head.mp4" in station.sent()
    assert f"{KEPT}/stack_blocks/{name}/episode_1/head.mp4" in station.sent()
    assert f"{KEPT}/stack_blocks/{name}/config.yaml" in station.sent()
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert [take["take"] for take in whole["uploaded"]] == [f"{name}/episode_0", f"stack_blocks/{name}/episode_1"]
    assert "task" not in whole["uploaded"][0] and whole["uploaded"][1]["task"] == "stack_blocks"


def test_a_take_uploaded_before_and_corrected_now_goes_under_its_task_and_names_the_old_copy(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    _as_recorded_before(station, session)
    name = session.name
    station.service = station.new_service()
    station.correct_task(session, ["episode_0"], "stack_blocks")
    _upload(station)
    _upload(station)
    assert station.state() == "up_to_date"
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert whole["uploaded"][0]["take"] == f"stack_blocks/{name}/episode_0"
    assert whole["uploaded"][0]["superseded"] == [f"{name}/episode_0"]
    assert f"{KEPT}/{name}/episode_0/head.mp4" in station.sent()


def test_a_take_left_part_way_before_is_sent_whole_under_its_task(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith("/zarr.json"))
    _upload(station)
    path = _ledger_file(station, session)
    held = json.loads(path.read_text())
    part = held["takes"][f"{session.name}/episode_0"]
    task = part.pop("task")
    assert part["state"] == "partial" and task == FILED and part["done"]
    path.write_text(json.dumps(held))
    before = len(_puts(station))
    station.service = station.new_service()
    _upload(station)
    assert station.state() == "up_to_date"
    # Its files sent before lie under the old name: every file goes under the task's folder.
    again = _puts(station)[before:]
    assert {
        f"{KEPT}/{FILED}/{session.name}/episode_0/{file}" for file in ("head.mp4", "pico/c/0", "zarr.json")
    } <= set(again)


# --- found in review -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["é", "タスク", "вода", ".", "..", "/", "___", "\x00"])
def test_a_task_of_which_no_letter_survives_still_has_a_folder_of_its_own(task: str):
    segment = plan.task_segment(task)
    assert segment != plan.NO_TASK and segment[0] not in "._-"
    assert plan.is_plain_name(segment) and segment.isascii()
    assert segment == plan.task_segment(f"  {task} ")


def test_tasks_of_which_no_letter_survives_are_each_their_own_folder():
    tasks = ["é", "è", "タスク", "タスク2", "вода", ".", "..", "/", "___"]
    assert len({plan.task_segment(task) for task in tasks}) == len(tasks)
    # Typed like the folder of one of them, a task does not land in it.
    assert plan.task_segment(plan.task_segment("é")) != plan.task_segment("é")


def test_a_batch_held_back_mid_send_gets_no_session_files_under_a_task_with_no_take_there(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    add_take(session, 1, "kept", task="sort_cups")
    station.set_up()
    kept = FOLDERS["kept_folder"]

    def hold_once(method: str, path: str) -> None:
        if method == "PUT" and "/episode_0/" in path:
            station.store.on_request = None
            station.service.hold_batch(session.name)

    station.store.on_request = hold_once
    _upload(station)
    # The take in flight was finished with the session's files beside it; the other task has nothing.
    assert f"{kept}/stack_blocks/{session.name}/config.yaml" in station.sent()
    assert station.sent(f"{kept}/sort_cups/") == []


def test_correcting_one_take_does_not_send_another_take_of_the_batch_twice(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks", size=30000)
    add_take(session, 1, "kept", task="sort_cups")
    station.set_up()
    kept = FOLDERS["kept_folder"]
    corrected: list[str] = []

    def correct_once(method: str, path: str) -> None:
        if method == "PUT" and "/episode_0/head.mp4" in path and not corrected:
            corrected.append(path)
            station.correct_task(session, ["episode_1"], "wipe_table")

    station.store.on_request = correct_once
    _upload(station)
    station.service.round()
    assert corrected and station.state() == "up_to_date"
    # Its video went once: each part of it, or the file whole, was put a single time.
    puts = [
        path for method, path, *_ in station.store.requests if method == "PUT" and "/episode_0/head.mp4" in path
    ]
    assert len([path for path in puts if "partNumber=" not in path or "partNumber=1&" in f"{path}&"]) == 1, puts
    assert station.sent(f"{kept}/sort_cups/") == [] and station.sent(f"{kept}/wipe_table/") != []


def test_a_take_finished_between_a_corrections_writing_and_its_report_names_the_copy_that_was_left(
    station: Station,
):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    station.set_up()
    name = session.name

    written: list[str] = []

    def write_then_tell(method: str, path: str) -> None:
        if method != "PUT":
            return
        if not written and path.endswith(f"/.upload-records/stack_blocks/{name}/episode_0.json"):
            # The correction has rewritten the take and has not told the uploader yet.
            written.append(path)
            station.correct_task(session, ["episode_0"], "sort_cups", tell=False)
        elif written and f"/stack_blocks/{name}/episode_0/" in path:
            # Told only once the route has let go of the batch: by then the take is on its way again,
            # still under the task it had.
            station.store.on_request = None
            station.service.takes_changed(session, ["episode_0"])

    station.store.on_request = write_then_tell
    _upload(station)
    assert station.store.on_request is None
    assert f"{KEPT}/.upload-records/stack_blocks/{name}/episode_0.json" in station.sent()
    _upload(station)
    _upload(station)
    assert station.state() == "up_to_date"
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert [take["take"] for take in whole["uploaded"]] == [f"sort_cups/{name}/episode_0"]
    assert whole["uploaded"][0]["superseded"] == [f"stack_blocks/{name}/episode_0"]


def test_a_take_sent_again_after_a_file_of_it_changed_supersedes_nothing(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", task="stack_blocks")
    station.set_up()
    name = session.name

    def rewrite(method: str, path: str) -> None:
        if method == "PUT" and path.endswith(f"/.upload-records/stack_blocks/{name}/episode_0.json"):
            station.store.on_request = None
            (session / "episode_0" / "head.mp4").write_bytes(b"written again")

    station.store.on_request = rewrite
    _upload(station)
    _upload(station)
    assert station.state() == "up_to_date"
    whole = _stored(station, f"{KEPT}/.upload-records/{name}.batch.json")
    assert [take["take"] for take in whole["uploaded"]] == [f"stack_blocks/{name}/episode_0"]
    assert "superseded" not in whole["uploaded"][0]


def _record_kept_before(held: dict) -> dict:
    """What a station noted of a batch's own record before takes were filed by task, from its upload record:
    the digest of that record in the form it had then, written out here and not taken from the uploader."""

    def vouched(entry: dict) -> dict:
        return {"files": entry["files"], "bytes": entry["bytes"], "record_sha256": entry["sha256"]}

    uploaded = []
    for location in sorted(held["takes"]):
        entry = held["takes"][location]
        take = {"take": location, "episode": entry["episode_id"], "outcome": entry["outcome"], **vouched(entry)}
        if location in held["aligned"]:
            take["aligned_copy"] = vouched(held["aligned"][location])
        uploaded.append(take)
    outcomes = [take["outcome"] for take in uploaded]
    record = {
        "egocap_batch_complete": 1,
        "batch": uploaded[0]["episode"].split("/")[0],
        "uploaded": uploaded,
        "counts": {
            "takes": len(uploaded),
            "uploaded": {outcome: outcomes.count(outcome) for outcome in sorted(set(outcomes))},
            "not_sent": {},
            "aligned_copies": sum("aligned_copy" in take for take in uploaded),
        },
    }
    content = json.dumps(record, indent=1, sort_keys=True).encode()
    return {"sha256": hashlib.sha256(content).hexdigest()}


def test_a_batch_that_was_complete_before_gets_no_new_record_of_its_own(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "flagged")
    station.set_up()
    _upload(station)
    was = json.loads(_ledger_file(station, session).read_text())["complete"]
    _as_recorded_before(station, session, lambda held: {**was, **_record_kept_before(held)})
    quiet = len(station.store.requests)
    station.service = station.new_service()
    _upload(station)
    _upload(station)
    # Nothing at all goes: the record the storage holds is the one this station would send.
    assert station.state() == "up_to_date" and len(station.store.requests) == quiet
