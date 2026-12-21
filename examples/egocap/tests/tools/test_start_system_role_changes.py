# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The launcher beside a change of the camera roles: a seed saved only by a start that goes ahead, never a lens
file moved or written, no start on a move that stands unfinished, and a start after the page moved the lens
files with their cameras."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_start_system_three_cameras as three

from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    ROLE_INTRINSICS,
)
from egocap.calibration.rectification_files import read_streams_state
from egocap.calibration.rectify import RemapTableError
from egocap_web import calibration_moves
from egocap_web.camera_assignment import StoredAssignment, read_assignment
from egocap_web.operator_settings import OperatorSettingsStore
from egocap_web.station_service import StationService, session_adapter
from egocap_web.stations import StationError, StationRegistry, StationStore, station_store_path

ss = three.ss
one_camera = three.one_camera
rectify_helpers = three.rectify_helpers
recorded_main = three.recorded_main
station_calibration = three.station_calibration

ROLES = {"ego": "head", "wrist_left": "left_wrist", "wrist_right": "right_wrist"}
SWAPPED = {"ego": "head", "wrist_left": "right_wrist", "wrist_right": "left_wrist"}
ON_THE_PAGE = "the page's Settings, Station tab"
SEED_SAVED = "--stream-role: saved"
WRISTS = ["--stream-role", "left_wrist=wrist_left", "--stream-role", "right_wrist=wrist_right"]
#: Steps of a move as the page's engine plans them: a lens file that follows its camera, and one set aside.
LEFT_TO_RIGHT = calibration_moves.MoveStep(LEFT_WRIST_INTRINSICS, "right_wrist", RIGHT_WRIST_INTRINSICS)
RIGHT_ASIDE = calibration_moves.MoveStep(RIGHT_WRIST_INTRINSICS, "elsewhere", None)
#: What the page's engine says of a file that names no camera and is not answered for: it stays, and is no step.
LEFT_STAYS = f"{LEFT_WRIST_INTRINSICS} names no camera: it stays under the left wrist role"


def _station_in_use(settings: Path, roles: dict) -> str:
    registry = StationRegistry().added({"name": "Bench A", "camera_roles": roles})
    station_id = registry.stations[0].station_id
    StationStore(station_store_path(settings)).save(registry.selecting(station_id))
    return station_id


def _camera_setup(settings: Path, roles: dict) -> None:
    OperatorSettingsStore(settings).update({"camera_roles": roles}, None, None)


def _argv(tmp_path: Path, *more: str, mutate=None) -> list[str]:
    return three._argv(three._profile(tmp_path, mutate), *more, roles=[])


def _files(*directories: Path) -> dict[str, str]:
    """Every file under the directories with the hash of its bytes: what a start may not have changed."""
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in directories
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _state(recorded):
    return read_streams_state(recorded.workdir / ss.STREAMS_STATE_FILE)


def _moves(**plan):
    """A stand-in for the page's answer to "what would this change of roles do to the lens files"."""
    asked: list[tuple] = []

    def answer(directory, before, after, *more):
        asked.append((directory, dict(before), dict(after)))
        return calibration_moves.MovePlan(**plan)

    answer.asked = asked
    return answer


# --- what was saved before the start: nothing, a station in use, the camera setup ----------------------------


def _nothing_saved(settings: Path) -> None:
    return None


def _a_station_with_its_head(settings: Path) -> None:
    _station_in_use(settings, {"ego": "head"})


def _a_camera_setup_with_its_head(settings: Path) -> None:
    _camera_setup(settings, {"ego": "head"})


SAVED_BEFORE = [_nothing_saved, _a_station_with_its_head, _a_camera_setup_with_its_head]


# --- every way a start that carries a seed is refused ---------------------------------------------------------
# Each arranges the refusal and answers with the arguments to add and a part of what the start then says. The
# flags give all three streams their roles, which none of the states above contradicts, so each start would save.


def _a_lens_file_solved_for_another_camera(case):
    # The page's engine is made to answer that nothing moves, so the stamp is what refuses.
    case.monkeypatch.setattr(ss, "plan_moves", _moves())
    three._calibrate_all(case.calibration, wrist_right=rectify_helpers.fisheye_record(camera="elsewhere"))
    three._save_plan(case.calibration, three.PLAN)
    return [], "was solved for camera 'elsewhere', and 'right_wrist' fills the role now"


def _a_role_switched_on_without_its_lens_file(case):
    three._calibrate_all(case.calibration, wrist_right=None)
    three._save_plan(case.calibration, three.PLAN)
    return [], f"{RIGHT_WRIST_INTRINSICS} could not be read"


def _a_plan_file_that_cannot_be_used(case):
    three._calibrate_all(case.calibration)
    three._save_plan(case.calibration, three.PLAN).write_text("{")
    return [], "error: the rectification plan "


def _a_table_that_cannot_be_written(case):
    def full(path, _plan):
        raise RemapTableError(f"{Path(path).name} could not be written")

    case.monkeypatch.setattr(ss, "write_remap_table", full)
    three._calibrate_all(case.calibration)
    three._save_plan(case.calibration, three.PLAN)
    return [], "rectify_ego.icrmap could not be written"


def _a_page_that_is_not_built(case):
    case.monkeypatch.setattr(ss, "FRONTEND_INDEX", case.tmp_path / "dist" / "index.html")
    return ["--no-rectify"], "error: the frontend is not built ("


def _a_port_that_is_taken(case):
    case.monkeypatch.setattr(ss, "port_taken", lambda kind, number, host="": True)
    case.monkeypatch.setattr(ss, "port_holder", lambda kind, number: None)
    return ["--no-rectify"], ") is already in use ("


def _a_timesync_tool_that_is_missing(case):
    def missing(path):
        raise ss.StartupError(f"the timesync tool {path} does not exist")

    case.monkeypatch.setattr(ss, "load_timesync_tool", missing)
    return ["--no-rectify"], "error: the timesync tool "


def _a_receiver_environment_that_cannot_be_set_up(case):
    def fails(_output=None):
        raise subprocess.CalledProcessError(1, ["bash", "setup.sh"])

    case.monkeypatch.delenv("EGOCAP_RECEIVER", raising=False)
    case.monkeypatch.setattr(ss, "ensure_receiver_environment", fails)
    return ["--no-rectify"], "returned non-zero exit status 1"


def _a_role_that_is_none(case):
    return ["--stream-role", "right_wrist=chest", "--no-rectify"], "--stream-role needs STREAM=ROLE"


def _a_stream_that_is_not_bridged(case):
    return ["--stream-role", "wrist=wrist_right", "--no-rectify"], "names a stream that is not bridged"


def _a_role_given_twice(case):
    return [
        "--stream-role",
        "left_wrist=wrist_right",
        "--no-rectify",
    ], "each stream and each role may be given once"


def _a_move_that_stands_unfinished(case):
    case.calibration.mkdir(parents=True, exist_ok=True)
    (case.calibration / calibration_moves.JOURNAL_NAME).write_text("{}")
    return ["--no-rectify"], "; no take is recorded"


def _a_seed_that_would_move_a_lens_file(case):
    case.monkeypatch.setattr(ss, "plan_moves", _moves(steps=(LEFT_TO_RIGHT,)))
    return ["--no-rectify"], f"saving that would move a lens file ({LEFT_WRIST_INTRINSICS})"


def _a_seed_whose_move_the_page_would_refuse(case):
    refusal = f"{RIGHT_WRIST_INTRINSICS} names no camera, so it cannot make way for the lens of 'left_wrist'"
    case.monkeypatch.setattr(ss, "plan_moves", _moves(refusal=refusal))
    return ["--no-rectify"], f"saving that would move a lens file ({refusal})"


REFUSALS = [
    _a_lens_file_solved_for_another_camera,
    _a_role_switched_on_without_its_lens_file,
    _a_plan_file_that_cannot_be_used,
    _a_table_that_cannot_be_written,
    _a_page_that_is_not_built,
    _a_port_that_is_taken,
    _a_timesync_tool_that_is_missing,
    _a_receiver_environment_that_cannot_be_set_up,
    _a_role_that_is_none,
    _a_stream_that_is_not_bridged,
    _a_role_given_twice,
    _a_move_that_stands_unfinished,
    _a_seed_that_would_move_a_lens_file,
    _a_seed_whose_move_the_page_would_refuse,
]


class _Case:
    def __init__(self, monkeypatch, tmp_path: Path, calibration: Path):
        self.monkeypatch, self.tmp_path, self.calibration = monkeypatch, tmp_path, calibration


@pytest.mark.parametrize("saved_before", SAVED_BEFORE, ids=lambda arrange: arrange.__name__.strip("_"))
@pytest.mark.parametrize("refusal", REFUSALS, ids=lambda arrange: arrange.__name__.strip("_"))
def test_a_refused_start_leaves_the_saved_roles_and_the_calibration_byte_for_byte_as_they_were(
    recorded_main,
    station_calibration,
    saved_roles_file,
    tmp_path: Path,
    capsys,
    monkeypatch,
    saved_before,
    refusal,
):
    saved_before(saved_roles_file)
    more, said = refusal(_Case(monkeypatch, tmp_path, station_calibration))
    before = _files(saved_roles_file.parent, station_calibration)
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS, *more]) == 1
    assert _files(saved_roles_file.parent, station_calibration) == before
    assert recorded_main.children == [] and recorded_main.deploys == []
    captured = capsys.readouterr()
    assert said in captured.err and SEED_SAVED not in captured.out


@pytest.mark.parametrize("saved_before", SAVED_BEFORE[1:], ids=lambda arrange: arrange.__name__.strip("_"))
def test_a_seed_beside_a_flag_that_contradicts_the_saved_roles_is_not_saved_either(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, saved_before
):
    saved_before(saved_roles_file)
    before = _files(saved_roles_file.parent)
    told = ["--stream-role", "left_wrist=ego", "--stream-role", "right_wrist=wrist_right", "--no-rectify"]
    assert "--stream-role says 'left_wrist' as ego, " in three._refused(
        recorded_main, capsys, _argv(tmp_path, *told)
    )
    assert _files(saved_roles_file.parent) == before


def test_a_seed_is_not_saved_while_the_saved_roles_cannot_be_read(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    station_store_path(saved_roles_file).parent.mkdir(parents=True)
    station_store_path(saved_roles_file).write_text("{")
    before = _files(saved_roles_file.parent)
    three._refused(recorded_main, capsys, [*_argv(tmp_path), *three.ROLE_ARGS, "--no-rectify"])
    assert _files(saved_roles_file.parent) == before


# --- a start that goes ahead saves the seed, once, when nothing can refuse it any more ------------------------


@pytest.mark.parametrize("saved_before", SAVED_BEFORE, ids=lambda arrange: arrange.__name__.strip("_"))
def test_a_start_that_goes_ahead_saves_the_seed_once_after_every_check_and_before_anything_is_started(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, monkeypatch, saved_before
):
    saved_before(saved_roles_file)
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    events: list[str] = []

    def noting(event: str, function):
        def noted(*args, **kwargs):
            events.append(event)
            return function(*args, **kwargs)

        return noted

    for name, event in (
        ("plan_rectifications", "planned"),
        ("write_streams_state", "stated"),
        ("ensure_receiver_environment", "receiver checked"),
        ("load_timesync_tool", "timesync checked"),
        ("write_assignment", "seed saved"),
    ):
        monkeypatch.setattr(ss, name, noting(event, getattr(ss, name)))
    monkeypatch.setattr(ss.subprocess, "run", noting("deploy", ss.subprocess.run))
    monkeypatch.setattr(ss.Stack, "start", noting("child", ss.Stack.start))
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS]) == 0
    assert events[:6] == ["planned", "stated", "receiver checked", "timesync checked", "seed saved", "deploy"]
    assert events.count("seed saved") == 1 and "child" in events
    assert read_assignment(saved_roles_file).roles == ROLES
    out = capsys.readouterr().out
    assert out.count(SEED_SAVED) == 1
    # Said when it is done: after the lines of the checks, before the first thing started.
    assert out.index("sender config ") < out.index(SEED_SAVED) < out.index("deploying the sender to")


@pytest.mark.parametrize("saved_before", SAVED_BEFORE, ids=lambda arrange: arrange.__name__.strip("_"))
def test_a_lens_file_that_names_no_camera_refuses_no_start_and_no_seed_and_is_warned_of(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, saved_before
):
    saved_before(saved_roles_file)
    three._calibrate_all(station_calibration, wrist_left=rectify_helpers.good_record())
    three._save_plan(station_calibration, three.PLAN)
    before = _files(station_calibration)
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS]) == 0
    out = capsys.readouterr().out
    assert three.unstamped_lens("left_wrist", LEFT_WRIST_INTRINSICS) in out and out.count(SEED_SAVED) == 1
    assert read_assignment(saved_roles_file).roles == ROLES
    # Corrected with the file as it is, and the file is left as it is: the launcher stamps nothing.
    corrected = _state(recorded_main).cameras["left_wrist"].rectification
    assert corrected["calibration"]["file"] == LEFT_WRIST_INTRINSICS
    assert _files(station_calibration) == before


def test_the_seed_is_what_the_start_goes_by_before_it_is_saved(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path
):
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS]) == 0
    assert {name: camera.role for name, camera in _state(recorded_main).cameras.items()} == {
        camera: role for role, camera in ROLES.items()
    }
    assert set(recorded_main.tables) == {f"rectify_{role}.icrmap" for role in ROLES}


def test_saved_roles_that_changed_while_the_start_was_checked_stop_it_and_are_not_written_over(
    recorded_main, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    _station_in_use(saved_roles_file, {"ego": "head"})
    checked = ss.load_timesync_tool

    def the_page_saves_meanwhile(path):
        # The last check before the seed is saved: by then another program has given the left wrist a camera.
        _station_in_use(saved_roles_file, {"ego": "head", "wrist_left": "right_wrist"})
        return checked(path)

    monkeypatch.setattr(ss, "load_timesync_tool", the_page_saves_meanwhile)
    refused = three._refused(recorded_main, capsys, [*_argv(tmp_path), *WRISTS, "--no-rectify"])
    assert refused == "error: the saved camera roles changed while this start was being checked; start again\n"
    assert read_assignment(saved_roles_file).roles == {
        "ego": "head",
        "wrist_left": "right_wrist",
        "wrist_right": None,
    }


# --- the seed never causes a lens file to move ----------------------------------------------------------------


def test_the_page_is_asked_what_the_seed_would_do_to_the_lens_files_before_it_is_accepted(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, monkeypatch
):
    _station_in_use(saved_roles_file, {"ego": "head"})
    answer = _moves()
    monkeypatch.setattr(ss, "plan_moves", answer)
    assert ss.main([*_argv(tmp_path), *WRISTS, "--no-rectify"]) == 0
    assert answer.asked == [
        (station_calibration.resolve(), {"ego": "head", "wrist_left": None, "wrist_right": None}, ROLES)
    ]


@pytest.mark.parametrize("told", [[], three.ROLE_ARGS])
def test_the_lens_files_are_not_asked_about_where_nothing_is_to_be_saved(
    recorded_main, saved_roles_file, tmp_path: Path, monkeypatch, told
):
    _station_in_use(saved_roles_file, ROLES)
    answer = _moves(refusal="never asked")
    monkeypatch.setattr(ss, "plan_moves", answer)
    assert ss.main([*_argv(tmp_path), *told, "--no-rectify"]) == 0
    assert answer.asked == []


def test_a_seed_that_would_move_a_lens_file_is_refused_and_says_which_files_and_where_they_are_moved(
    recorded_main, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    monkeypatch.setattr(ss, "plan_moves", _moves(steps=(LEFT_TO_RIGHT, RIGHT_ASIDE), will=("not repeated",)))
    crossed = ["--stream-role", "right_wrist=wrist_right", "--stream-role", "left_wrist=wrist_left"]
    assert three._refused(recorded_main, capsys, _argv(tmp_path, *crossed, "--no-rectify")) == (
        "error: --stream-role says 'right_wrist' as wrist_right, 'left_wrist' as wrist_left, and saving that "
        f"would move a lens file ({LEFT_WRIST_INTRINSICS}, {RIGHT_WRIST_INTRINSICS}), which only the page does; "
        f"start without --stream-role and assign the cameras on {ON_THE_PAGE}, which says what becomes of each "
        "file before it saves\n"
    )


def test_the_launcher_answers_for_no_file_that_names_no_camera_when_it_asks_what_its_seed_would_do(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, monkeypatch
):
    # "follow" is an operator's answer on the page. The launcher gives the engine the roles and nothing else.
    three._calibrate_all(station_calibration, **three._unstamped())
    given: list[tuple[tuple, dict]] = []
    engine = calibration_moves.plan_moves

    def noting(directory, was, will_be, *more, **named):
        given.append((more, named))
        return engine(directory, was, will_be, *more, **named)

    monkeypatch.setattr(ss, "plan_moves", noting)
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS, "--no-rectify"]) == 0
    assert given == [((), {})]


def test_a_seed_whose_plan_only_says_that_a_file_that_names_no_camera_stays_is_saved(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    # What stays is said by the page's engine and is no step: nothing of the file would change with the roles.
    monkeypatch.setattr(ss, "plan_moves", _moves(will=(LEFT_STAYS,)))
    assert ss.main([*_argv(tmp_path), *WRISTS, "--no-rectify"]) == 0
    assert capsys.readouterr().out.count(SEED_SAVED) == 1


def test_any_step_of_a_seeds_plan_refuses_it_in_the_one_sentence_of_a_move(
    recorded_main, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    # A plan made with no answer holds no step that names a file; were one there, it is refused like any other.
    recorded = calibration_moves.MoveStep(LEFT_WRIST_INTRINSICS, "left_wrist", LEFT_WRIST_INTRINSICS, stamps=True)
    monkeypatch.setattr(ss, "plan_moves", _moves(steps=(recorded,)))
    assert three._refused(recorded_main, capsys, _argv(tmp_path, *WRISTS, "--no-rectify")) == (
        "error: --stream-role says 'left_wrist' as wrist_left, 'right_wrist' as wrist_right, and saving that "
        f"would move a lens file ({LEFT_WRIST_INTRINSICS}), which only the page does; start without "
        f"--stream-role and assign the cameras on {ON_THE_PAGE}, which says what becomes of each file before it "
        "saves\n"
    )
    assert not saved_roles_file.parent.exists()


def test_a_seed_the_page_would_refuse_to_move_the_files_for_is_refused_with_the_pages_reason(
    recorded_main, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    reason = f"{RIGHT_WRIST_INTRINSICS} names no camera, so it cannot make way for the lens of 'left_wrist'"
    monkeypatch.setattr(ss, "plan_moves", _moves(refusal=reason))
    refused = three._refused(recorded_main, capsys, _argv(tmp_path, *WRISTS, "--no-rectify"))
    assert f", and saving that would move a lens file ({reason}), which only the page does; " in refused


def _assignments(cameras: tuple[str, ...]) -> list[dict[str, str | None]]:
    """Every way to give the three roles a camera of ``cameras`` each, or none, no camera twice."""
    choices = itertools.product((None, *cameras), repeat=len(ROLES))
    return [
        dict(zip(ROLES, chosen, strict=True))
        for chosen in choices
        if len({camera for camera in chosen if camera is not None}) == sum(camera is not None for camera in chosen)
    ]


def test_no_seed_takes_a_role_from_a_camera_and_none_is_refused_or_asked_about_a_file_that_names_no_camera(
    station_calibration, saved_roles_file, monkeypatch
):
    # Every seed the launcher accepts is held here against every saved assignment: none takes a role from a
    # camera or gives a camera another role, and over lens files and a head position that name no camera the
    # page's own engine plans nothing and asks nothing for any of them. No file is written.
    three._calibrate_all(station_calibration, **three._unstamped())
    position = {"T_headset_camera": [[1.0, 0.0, 0.0, 0.0]] * 4, "pose_source": "openxr"}
    (station_calibration / HEAD_EXTRINSICS).write_text(json.dumps(position))
    before = _files(station_calibration)
    streams = [name for name, _size, _role in three.STREAMS]
    asked: list[tuple[dict, dict]] = []
    engine = calibration_moves.plan_moves

    def noting(directory, was, will_be, *more):
        asked.append((dict(was), dict(will_be)))
        return engine(directory, was, will_be, *more)

    monkeypatch.setattr(ss, "plan_moves", noting)
    accepted = 0
    for saved in _assignments((*streams, "elsewhere")):
        stored = StoredAssignment(saved, "the camera setup")
        monkeypatch.setattr(ss, "read_assignment", lambda _file, stored=stored: stored)
        for told in _assignments(tuple(streams)):
            pairs = [f"{stream}={role}" for role, stream in told.items() if stream is not None]
            try:
                _roles, _labels, seed = ss.assigned_roles(pairs, streams, saved_roles_file, station_calibration)
            except ss.StartupError as refused:
                # Refused only for contradicting what is saved, never for the files.
                assert ", and the camera setup assigns " in str(refused)
                continue
            accepted += seed is not None
    assert accepted > 100 and len(asked) == accepted
    for was, will_be in asked:
        assert all(will_be[role] == camera for role, camera in was.items() if camera is not None)
        assert engine(station_calibration, was, will_be) == calibration_moves.MovePlan()
    assert _files(station_calibration) == before


def test_the_real_engine_refuses_a_seed_that_gives_a_camera_another_role_than_its_stamped_lens_lies_under(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # Each lens file names the camera of its role; the seed gives the wrists each other's roles.
    three._calibrate_all(station_calibration)
    before = _files(station_calibration)
    crossed = ["--stream-role", "left_wrist=wrist_right", "--stream-role", "right_wrist=wrist_left"]
    refused = three._refused(recorded_main, capsys, _argv(tmp_path, *crossed, "--no-rectify"))
    assert refused.startswith(
        "error: --stream-role says 'left_wrist' as wrist_right, 'right_wrist' as wrist_left, and saving that "
        f"would move a lens file ({LEFT_WRIST_INTRINSICS}, {RIGHT_WRIST_INTRINSICS}), which only the page does; "
    )
    assert _files(station_calibration) == before and not saved_roles_file.parent.exists()


def test_the_real_engine_refuses_a_seed_beside_a_stamped_lens_file_copied_under_a_second_role(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # The left wrist's lens also lies under the right wrist's name: a save on the page would set the copy aside.
    copied = rectify_helpers.fisheye_record(camera="left_wrist")
    three._calibrate_all(station_calibration, wrist_left=copied, wrist_right=copied)
    before = _files(station_calibration)
    refused = three._refused(recorded_main, capsys, [*_argv(tmp_path), *three.ROLE_ARGS, "--no-rectify"])
    assert f"saving that would move a lens file ({RIGHT_WRIST_INTRINSICS}), which only the page does; " in refused
    assert _files(station_calibration) == before and not saved_roles_file.parent.exists()


def test_the_real_engine_lets_a_seed_through_that_gives_each_camera_the_role_its_lens_lies_under(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path
):
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    before = _files(station_calibration)
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS]) == 0
    assert read_assignment(saved_roles_file).roles == ROLES and _files(station_calibration) == before


# --- a move that stands unfinished stops the start, in the backend's sentence ------------------------------------

BACKEND_ALONE = "uv run uvicorn egocap_web.app:app --app-dir backend"
#: Sentences as the backend could say them of a move; the launcher repeats whichever it is given.
A_START_ENDS_IT = "the lens files are half-way to their new names; no take is recorded until a backend start"
BY_HAND = "the move cannot be finished; no take is recorded. Remove role_change_journal.json and start again"


def _journal(directory: Path, content: str = "{}") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    journal = directory / calibration_moves.JOURNAL_NAME
    journal.write_text(content)
    return journal


def _standing(monkeypatch, sentence: str, start_ends_it: bool) -> None:
    """The backend's answer to "does a move stand unfinished here", as the launcher is given it."""
    answer = SimpleNamespace(sentence=sentence, start_ends_it=start_ends_it)
    monkeypatch.setattr(ss, "standing_move", lambda directory: answer)


def _given(calibration: Path, saved_roles_file: Path) -> str:
    return (
        f"  EGOCAP_CALIBRATION_DIR={calibration.resolve()} "
        f"EGOCAP_OPERATOR_SETTINGS_FILE={ss.EGOCAP_ROOT / saved_roles_file} "
        f"EGOCAP_STATION_CONFIG={one_camera.EXAMPLE_STATION} {BACKEND_ALONE}"
    )


def _a_swap_stopped_where_the_roles_are_saved(directory: Path) -> None:
    """The page's engine exchanging the wrists' lens files, stopped after the files lie under their new names."""

    def stopped() -> None:
        raise OSError("stopped")

    plan = calibration_moves.plan_moves(directory, ROLES, SWAPPED)
    assert len(plan.steps) == 2
    with pytest.raises(calibration_moves.MoveUnfinished):
        calibration_moves.apply_moves(directory, plan, stopped, {"station": None, "camera_roles": SWAPPED})


def test_a_move_a_backend_start_ends_stops_the_start_with_the_command_for_the_backend_alone(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    _standing(monkeypatch, A_START_ENDS_IT, True)
    refused = three._refused(recorded_main, capsys, _argv(tmp_path))
    sentence, command = refused.rstrip("\n").split("\n")
    assert sentence == (
        f"error: {A_START_ENDS_IT}; the launcher moves no file: start the page's backend alone once, which "
        "finishes the move, or drops it when it had changed no file yet, and says in its log what stopped it if "
        f"it could not; stop it with Ctrl-C and start the stack again. In {ss.EGOCAP_ROOT}:"
    )
    assert command == _given(station_calibration, saved_roles_file)


def test_a_move_no_backend_start_ends_is_said_as_the_backend_says_it_and_no_start_is_promised_to_finish_it(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    _standing(monkeypatch, BY_HAND, False)
    refused = three._refused(recorded_main, capsys, _argv(tmp_path))
    sentence, command = refused.rstrip("\n").split("\n")
    assert sentence == (
        f"error: {BY_HAND}. The launcher moves and removes no file: the file is "
        f"{station_calibration.resolve() / 'role_change_journal.json'}, and once it is gone the stack starts "
        "again, backend included. A backend started alone is given this station's files so (this version's in "
        f"{ss.EGOCAP_ROOT}):"
    )
    assert command == _given(station_calibration, saved_roles_file)
    assert "finishes the move" not in refused and "start the page's backend alone once" not in refused


def test_a_swap_the_page_left_with_its_files_moved_and_its_roles_unsaved_is_one_a_backend_start_ends(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    three._calibrate_all(station_calibration)
    _station_in_use(saved_roles_file, ROLES)
    _a_swap_stopped_where_the_roles_are_saved(station_calibration)
    before = _files(station_calibration, saved_roles_file.parent)
    refused = three._refused(recorded_main, capsys, _argv(tmp_path))
    assert refused.startswith(
        f"error: {calibration_moves.HALF_DONE}; the launcher moves no file: start the page's backend alone once, "
    )
    assert refused.rstrip("\n").split("\n")[1] == _given(station_calibration, saved_roles_file)
    assert _files(station_calibration, saved_roles_file.parent) == before


@pytest.mark.parametrize(
    "journal",
    [
        pytest.param("{}", id="not a journal this software wrote"),
        pytest.param("{", id="damaged"),
        pytest.param('{"version": 99, "steps": [], "did": [], "roles": {}}', id="a newer layout"),
    ],
)
def test_a_journal_no_backend_start_can_end_is_said_in_the_backends_sentence_and_not_as_finished_by_a_start(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, journal
):
    _journal(station_calibration, journal)
    standing = calibration_moves.standing_move(station_calibration)
    assert not standing.start_ends_it
    refused = three._refused(recorded_main, capsys, _argv(tmp_path))
    assert refused.startswith(f"error: {standing.sentence}. The launcher moves and removes no file: the file is ")
    assert "start the page's backend alone once" not in refused


def test_the_command_for_the_backend_alone_gives_it_what_this_launcher_gives_its_own_backend(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # A directory with a space in its name: the command is one to paste into a shell.
    spaced = tmp_path / "station calibration"
    _journal(spaced)
    argv = _argv(tmp_path)
    with pytest.MonkeyPatch.context() as elsewhere:
        elsewhere.setenv("EGOCAP_CALIBRATION_DIR", str(spaced))
        command = three._refused(recorded_main, capsys, argv).rstrip("\n").split("\n")[1]
        words = shlex.split(command)
        said = dict(word.split("=", 1) for word in words[:3])
        assert words[3:] == ["uv", "run", "uvicorn", "egocap_web.app:app", "--app-dir", "backend"]
        (spaced / calibration_moves.JOURNAL_NAME).unlink()
        assert ss.main(argv) == 0
    backend = next(child for child in recorded_main.children if child.name == "backend")
    assert said == {name: backend.env[name] for name in said} and len(said) == 3
    assert said["EGOCAP_CALIBRATION_DIR"] == str(spaced.resolve())


@pytest.mark.parametrize("start_ends_it", [True, False])
def test_a_standing_move_is_said_before_the_roles_or_any_calibration_file_is_read(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, monkeypatch, start_ends_it
):
    _standing(monkeypatch, A_START_ENDS_IT, start_ends_it)
    # A registry that cannot be read and a plan that cannot be used would each be spoken of first.
    station_store_path(saved_roles_file).parent.mkdir(parents=True)
    station_store_path(saved_roles_file).write_text("{")
    three._save_plan(station_calibration, three.PLAN).write_text("{")

    def never(*_args, **_kwargs):
        raise AssertionError("read while a move stands unfinished")

    for reader in ("read_assignment", "plan_moves", "report_pose_sources", "plan_rectifications"):
        monkeypatch.setattr(ss, reader, never)
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS]) == 1
    captured = capsys.readouterr()
    # Where its own log is, is all a start says before it refuses.
    (only,) = captured.out.splitlines()
    assert captured.err.startswith(f"error: {A_START_ENDS_IT}") and only.startswith("launcher log: ")
    assert recorded_main.children == [] and recorded_main.deploys == []


def test_a_standing_move_stops_a_start_that_bridges_nothing_too(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    journal = _journal(station_calibration)
    bare = [*one_camera.MOCK_TRACKING, "--sender-config", str(three._profile(tmp_path))]
    assert ss.main(bare) == 1 and recorded_main.children == []
    assert "; no take is recorded" in capsys.readouterr().err
    journal.unlink()
    assert ss.main(bare) == 0


def test_the_launcher_never_touches_the_journal_or_a_lens_file(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path
):
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    _journal(station_calibration)
    before = _files(station_calibration)
    assert ss.main(_argv(tmp_path)) == 1
    assert _files(station_calibration) == before
    (station_calibration / calibration_moves.JOURNAL_NAME).unlink()
    before = _files(station_calibration)
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS]) == 0
    assert _files(station_calibration) == before


# --- after the page moved the lens files with their cameras ---------------------------------------------------


def _the_page(settings: Path, calibration: Path) -> StationService:
    """The page's backend as far as a change of the camera roles goes: the real station service on the
    station's registry and calibration directory, with no take being recorded."""

    async def rotate() -> None:
        return None

    session = session_adapter(
        offered_cameras=lambda: frozenset(),
        change_blocked=lambda: None,
        show_label=lambda label: None,
        rotate_batch=rotate,
        renamed=lambda previous, name: None,
    )
    store = StationStore(station_store_path(settings))
    setup = OperatorSettingsStore(settings)
    return StationService(
        store, session, "Deployment", calibration_dir=lambda: calibration, camera_setup=setup.current
    )


#: The operator's choice on the page that each wrist's lens file, which names no camera, stays where it is.
WRIST_FILES_STAY = {LEFT_WRIST_INTRINSICS: "stay", RIGHT_WRIST_INTRINSICS: "stay"}


def _the_page_assigns(settings: Path, calibration: Path, roles: dict, unnamed: dict) -> tuple[str, ...]:
    """The roles in effect changed on the page, with the operator's choice for each lens file that names no
    camera: the station in use saved, or with none in use the Camera setup. Answers with what the page says
    the change did."""
    page = _the_page(settings, calibration)
    in_use = page.registry.selected_id
    asked = {"camera_roles": roles, "unnamed": unnamed}
    if in_use is not None:
        return asyncio.run(page.update(in_use, asked))
    saving = page.save_camera_setup(OperatorSettingsStore(settings), asked, None, None)
    return asyncio.run(saving)[1]


def test_a_start_after_the_page_swapped_stamped_wrists_corrects_each_camera_with_its_own_lens_under_its_new_role(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.SAME_VIEW)
    station_id = _station_in_use(saved_roles_file, ROLES)
    lens_of = {
        camera: hashlib.sha256((station_calibration / ROLE_INTRINSICS[role]).read_bytes()).hexdigest()
        for role, camera in ROLES.items()
    }
    page = _the_page(saved_roles_file, station_calibration)
    moved = asyncio.run(page.update(station_id, {"camera_roles": SWAPPED}))
    # The page moved both wrist files and left no move half-done.
    assert len(moved) == 2 and all(" moved to " in sentence for sentence in moved)
    assert not (station_calibration / calibration_moves.JOURNAL_NAME).exists()
    assert read_assignment(saved_roles_file).roles == SWAPPED
    assert ss.main(_argv(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "stream 'left_wrist': wrist_right, 640x480, track sensing-left_wrist\n" in out
    assert "stream 'right_wrist': wrist_left, 640x496, track sensing-right_wrist\n" in out
    cameras = _state(recorded_main).cameras
    for role, camera in SWAPPED.items():
        corrected = cameras[camera]
        assert corrected.role == role and corrected.rectified
        assert corrected.rectification["calibration"]["file"] == ROLE_INTRINSICS[role]
        assert corrected.rectification["calibration"]["sha256"] == lens_of[camera]
    assert set(recorded_main.tables) == {f"rectify_{role}.icrmap" for role in ROLES}


def test_a_start_after_the_page_swapped_wrists_over_lens_files_that_name_no_camera_finds_every_file_as_it_was(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # No file says whose it is. With no choice made the page saves nothing; chosen to stay, the change of
    # hands writes a camera into none: each file stays under its role, and the start warns of each as before.
    three._calibrate_all(station_calibration, **three._unstamped())
    three._save_plan(station_calibration, three.SAME_VIEW)
    _station_in_use(saved_roles_file, ROLES)
    before = _files(station_calibration)
    with pytest.raises(StationError, match="name no camera, so it cannot be told which camera each belongs to"):
        _the_page_assigns(saved_roles_file, station_calibration, SWAPPED, {})
    assert read_assignment(saved_roles_file).roles == ROLES and _files(station_calibration) == before
    did = _the_page_assigns(saved_roles_file, station_calibration, SWAPPED, WRIST_FILES_STAY)
    assert sum(" stayed under the " in sentence for sentence in did) == 2
    assert not any(" recorded as " in sentence for sentence in did)
    assert read_assignment(saved_roles_file).roles == SWAPPED and _files(station_calibration) == before
    assert ss.main(_argv(tmp_path, mutate=three._same_size)) == 0
    assert three._warned(capsys) == [
        three.unstamped_lens("head", HEAD_INTRINSICS),
        three.unstamped_lens("left_wrist", RIGHT_WRIST_INTRINSICS),
        three.unstamped_lens("right_wrist", LEFT_WRIST_INTRINSICS),
    ]
    cameras = _state(recorded_main).cameras
    for role, camera in SWAPPED.items():
        assert cameras[camera].role == role
        assert cameras[camera].rectification["calibration"]["file"] == ROLE_INTRINSICS[role]
    assert _files(station_calibration) == before


def test_a_start_after_the_page_swapped_wrists_whose_unnamed_lens_files_were_answered_to_follow_finds_each_moved(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # The operator's answer on the page, and nothing of the launcher's, names each wrist's file for the camera
    # that had the role; the files then follow their cameras.
    three._calibrate_all(station_calibration, **three._unstamped())
    three._save_plan(station_calibration, three.SAME_VIEW)
    station_id = _station_in_use(saved_roles_file, ROLES)
    lens_of = {
        camera: json.loads((station_calibration / ROLE_INTRINSICS[role]).read_text())["K"]
        for role, camera in ROLES.items()
    }
    assert len({json.dumps(matrix) for matrix in lens_of.values()}) == 3
    follow = {LEFT_WRIST_INTRINSICS: "follow", RIGHT_WRIST_INTRINSICS: "follow"}
    moved = asyncio.run(
        _the_page(saved_roles_file, station_calibration).update(
            station_id, {"camera_roles": SWAPPED, "unnamed": follow}
        )
    )
    assert sum(" recorded as the lens of " in sentence for sentence in moved) == 2
    assert not (station_calibration / calibration_moves.JOURNAL_NAME).exists()
    assert ss.main(_argv(tmp_path, mutate=three._same_size)) == 0
    # The head's file still names no camera; each wrist's names its camera now, and is used without a word.
    assert three._warned(capsys) == [three.unstamped_lens("head", HEAD_INTRINSICS)]
    cameras = _state(recorded_main).cameras
    for role, camera in SWAPPED.items():
        installed = station_calibration / ROLE_INTRINSICS[role]
        record = json.loads(installed.read_text())
        assert record["K"] == lens_of[camera] and record.get("camera") == (None if role == "ego" else camera)
        corrected = cameras[camera].rectification["calibration"]
        assert cameras[camera].role == role and corrected["file"] == ROLE_INTRINSICS[role]
        assert corrected["sha256"] == hashlib.sha256(installed.read_bytes()).hexdigest()


@pytest.mark.parametrize("saved_before", SAVED_BEFORE[:2], ids=lambda arrange: arrange.__name__.strip("_"))
def test_wrists_seeded_crossed_over_lens_files_that_name_no_camera_and_put_right_on_the_page_leave_no_file_stamped(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, saved_before
):
    # Each file is right for the camera of its role, and names none. A first start is told the wrists the wrong
    # way round; the page then exchanges them, each file chosen to stay; a start follows.
    saved_before(saved_roles_file)
    three._calibrate_all(station_calibration, **three._unstamped())
    three._save_plan(station_calibration, three.SAME_VIEW)
    before = _files(station_calibration)
    crossed = ["head=ego", "left_wrist=wrist_right", "right_wrist=wrist_left"]
    seed = [arg for pair in crossed for arg in ("--stream-role", pair)]
    assert ss.main(_argv(tmp_path, *seed, mutate=three._same_size)) == 0
    out = capsys.readouterr().out
    assert out.count(SEED_SAVED) == 1 and out.count(" is not stamped for a camera") == 3
    assert read_assignment(saved_roles_file).roles == SWAPPED and _files(station_calibration) == before
    # The flags put right are the page's word against the flag's, so the page is where the wrists are exchanged.
    assert ss.main(_argv(tmp_path, *three.ROLE_ARGS, mutate=three._same_size)) == 1
    assert ", or change them on the page's Settings, Station tab\n" in capsys.readouterr().err
    did = _the_page_assigns(saved_roles_file, station_calibration, ROLES, WRIST_FILES_STAY)
    assert sum(" stayed under the " in sentence for sentence in did) == 2
    assert not any(" recorded as " in sentence for sentence in did)
    assert read_assignment(saved_roles_file).roles == ROLES and _files(station_calibration) == before
    assert ss.main(_argv(tmp_path, mutate=three._same_size)) == 0
    # Every camera is corrected with the file of its true role, no file names a camera, and each is warned of.
    assert three._warned(capsys) == [
        three.unstamped_lens("head", HEAD_INTRINSICS),
        three.unstamped_lens("left_wrist", LEFT_WRIST_INTRINSICS),
        three.unstamped_lens("right_wrist", RIGHT_WRIST_INTRINSICS),
    ]
    assert _files(station_calibration) == before
    lenses = station_calibration.glob("*_intrinsics.json")
    assert not any("camera" in json.loads(path.read_text()) for path in lenses)


def test_lens_files_left_under_the_wrong_roles_without_a_move_are_still_refused_by_their_stamps(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # The roles were changed where the page's backend did not see it, so no file followed its camera.
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.SAME_VIEW)
    _station_in_use(saved_roles_file, SWAPPED)
    before = _files(station_calibration)
    refused = three._refused(recorded_main, capsys, _argv(tmp_path))
    assert "was solved for camera 'right_wrist', and 'left_wrist' fills the role now" in refused
    assert _files(station_calibration) == before
