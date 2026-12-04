# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The launcher and the saved camera roles: read at each start, seeded by --stream-role, never contradicted."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_start_system_three_cameras as three

from egocap.calibration.rectification_files import read_streams_state
from egocap_web.camera_assignment import AssignmentUnreadable, read_assignment
from egocap_web.operator_settings import OperatorSettingsStore
from egocap_web.stations import StationRegistry, StationStore, station_store_path

ss = three.ss
one_camera = three.one_camera
recorded_main = three.recorded_main
station_calibration = three.station_calibration

ROLES = {"ego": "head", "wrist_left": "left_wrist", "wrist_right": "right_wrist"}
SWAPPED = {"ego": "head", "wrist_left": "right_wrist", "wrist_right": "left_wrist"}
ON_THE_PAGE = "the page's Settings, Station tab"


def _station_in_use(settings: Path, roles: dict, labels: dict | None = None) -> None:
    fields = {"name": "Bench A", "camera_roles": roles, **({"camera_labels": labels} if labels else {})}
    registry = StationRegistry().added(fields)
    StationStore(station_store_path(settings)).save(registry.selecting(registry.stations[0].station_id))


def _argv(tmp_path: Path, *more: str) -> list[str]:
    return three._argv(three._profile(tmp_path), *more, roles=[])


def _bridge(recorded) -> str:
    return one_camera._command(recorded, "bridge")


def _state(recorded):
    return read_streams_state(recorded.workdir / ss.STREAMS_STATE_FILE)


# --- a start with nothing saved -------------------------------------------------------------------------------


def test_three_streams_with_no_saved_roles_start_as_received_with_no_role_each_on_its_ids_track(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # Every calibration and every plan entry is there: a role guessed from a name or a place would correct.
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    assert ss.main(_argv(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "stream 'head': no camera role, 640x496, track sensing-head\n" in out
    assert "stream 'right_wrist': no camera role, 640x496, track sensing-right_wrist\n" in out
    assert (
        "'head', 'left_wrist' and 'right_wrist' have no camera role and are published as received: identify the "
        f"cameras on {ON_THE_PAGE}, then start the stack again to apply the roles\n"
    ) in out
    bridge = _bridge(recorded_main)
    assert "--stream head=sensing-head:2 --stream left_wrist=sensing-left_wrist:2" in bridge
    assert "--gpu-step" not in bridge and recorded_main.tables == {}
    state = _state(recorded_main)
    assert [(camera.role, camera.rectified) for camera in state.cameras.values()] == [(None, False)] * 3
    assert state.devices == {"head": "0", "left_wrist": "1", "right_wrist": "2"}
    assert state.capture_backend == "sipl"
    # Nothing was told, so nothing is saved for the page to find.
    assert not saved_roles_file.exists() and not station_store_path(saved_roles_file).exists()


def test_the_backend_is_named_the_file_the_roles_were_read_from(recorded_main, saved_roles_file, tmp_path: Path):
    assert ss.main(_argv(tmp_path)) == 0
    backend = next(child for child in recorded_main.children if child.name == "backend")
    assert backend.env["EGOCAP_OPERATOR_SETTINGS_FILE"] == str(ss.EGOCAP_ROOT / saved_roles_file)


# --- a start with saved roles ---------------------------------------------------------------------------------


def test_the_saved_roles_of_the_station_in_use_decide_the_corrections_with_no_flag_and_no_track(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    _station_in_use(saved_roles_file, ROLES, {"head": "J1", "left_wrist": "port B"})
    assert ss.main(_argv(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "stream 'head' (port label 'J1'): ego, 640x496, track sensing-head\n" in out
    assert "stream 'left_wrist' (port label 'port B'): wrist_left, 640x480, track sensing-left_wrist\n" in out
    assert "stream 'right_wrist': wrist_right, 640x496, track sensing-right_wrist\n" in out
    assert "no camera role" not in out and "--stream-role" not in out
    assert {name: camera.role for name, camera in _state(recorded_main).cameras.items()} == {
        "head": "ego",
        "left_wrist": "wrist_left",
        "right_wrist": "wrist_right",
    }
    assert set(recorded_main.tables) == {
        "rectify_ego.icrmap",
        "rectify_wrist_left.icrmap",
        "rectify_wrist_right.icrmap",
    }


def test_a_port_label_is_printed_quoted_so_that_typed_text_cannot_pass_for_the_rest_of_the_line(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    # A label the page accepts: one printable line of at most 24 characters.
    _station_in_use(saved_roles_file, ROLES, {"left_wrist": "J2): ego, 1x1, track x", "head": "it's J1"})
    assert ss.main([*_argv(tmp_path), "--no-rectify"]) == 0
    out = capsys.readouterr().out
    assert "stream 'left_wrist' (port label 'J2): ego, 1x1, track x'): wrist_left, 640x480, track " in out
    assert "stream 'head' (port label \"it's J1\"): ego, 640x496, track sensing-head\n" in out
    assert "stream 'left_wrist' (port label J2): ego, 1x1, track x" not in out


def test_with_no_station_in_use_the_camera_setup_states_the_port_labels(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    setup = {"camera_roles": {"ego": "head"}, "camera_labels": {"head": "J1", "right_wrist": "J3"}}
    OperatorSettingsStore(saved_roles_file).update(setup, None, None)
    assert ss.main([*_argv(tmp_path), "--no-rectify"]) == 0
    out = capsys.readouterr().out
    assert "stream 'head' (port label 'J1'): ego, 640x496, track sensing-head\n" in out
    assert "stream 'right_wrist' (port label 'J3'): no camera role, 640x496, track sensing-right_wrist\n" in out
    assert "stream 'left_wrist': no camera role, 640x480, track sensing-left_wrist\n" in out


def test_with_no_station_in_use_the_camera_setup_holds_the_roles(recorded_main, saved_roles_file, tmp_path: Path):
    OperatorSettingsStore(saved_roles_file).update({"camera_roles": {"ego": "left_wrist"}}, None, None)
    assert ss.main([*_argv(tmp_path), "--no-rectify"]) == 0
    bridge = _bridge(recorded_main)
    assert "--stream head=sensing-head:2 --stream left_wrist=sensing-left_wrist:2" in bridge
    assert "--stream right_wrist=sensing-right_wrist:2" in bridge
    # The tracks say nothing of the roles: the camera the setup names is the head, and the stream called head
    # is not.
    assert {name: camera.role for name, camera in _state(recorded_main).cameras.items()} == {
        "head": None,
        "left_wrist": "ego",
        "right_wrist": None,
    }


def test_wrists_exchanged_where_no_lens_file_followed_are_not_corrected_with_each_others_lenses(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # Each lens file still names the camera it was solved for and lies where it lay: the roles changed hands in
    # the registry alone, which the page's backend, moving the files, never leaves so.
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    _station_in_use(saved_roles_file, SWAPPED)
    refused = three._refused(recorded_main, capsys, _argv(tmp_path))
    assert refused.startswith("error: cannot rectify stream 'left_wrist' (role wrist_right, calibration ")
    assert "was solved for camera 'right_wrist', and 'left_wrist' fills the role now" in refused


def test_a_station_that_assigns_two_of_three_cameras_starts_the_third_without_a_role(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    _station_in_use(saved_roles_file, {"ego": "head", "wrist_right": "right_wrist"})
    assert ss.main([*_argv(tmp_path), "--no-rectify"]) == 0
    out = capsys.readouterr().out
    assert "stream 'left_wrist': no camera role, 640x480, track sensing-left_wrist\n" in out
    assert "'left_wrist' has no camera role and is published as received: identify the cameras on " in out
    assert "--stream head=sensing-head:2 --stream left_wrist=sensing-left_wrist:2" in _bridge(recorded_main)


# --- roles the rectification plan switches on and no stream fills ---------------------------------------------

NOT_FILLED = "which no bridged stream fills"


@pytest.mark.parametrize(
    ("assigned", "said"),
    [
        (
            {},
            "WARNING: the rectification plan switches on ego, wrist_left and wrist_right, and no bridged stream "
            "fills those roles yet; nothing is rectified for them until the cameras are given their roles\n",
        ),
        (
            {"ego": "head"},
            "WARNING: the rectification plan switches on wrist_left and wrist_right, and no bridged stream fills "
            "those roles yet; nothing is rectified for them until the cameras are given their roles\n",
        ),
        (
            {"ego": "head", "wrist_right": "right_wrist"},
            "WARNING: the rectification plan switches on wrist_left, and no bridged stream fills that role yet; "
            "nothing is rectified for it until the cameras are given their roles\n",
        ),
    ],
)
def test_planned_roles_that_wait_for_streams_without_a_role_are_said_in_one_sentence(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, assigned, said
):
    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    _station_in_use(saved_roles_file, assigned)
    assert ss.main(_argv(tmp_path)) == 0
    out = capsys.readouterr().out
    assert out.count("WARNING: the rectification plan switches on ") == 1 and said in out
    assert NOT_FILLED not in out
    assert {name for name, camera in _state(recorded_main).cameras.items() if camera.rectified} == set(
        assigned.values()
    )


def test_a_planned_role_no_stream_fills_is_warned_of_by_itself_when_every_stream_has_its_role(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    def head_alone_with_a_wrist(config):
        del config["streams"][2]

    three._calibrate_all(station_calibration)
    three._save_plan(station_calibration, three.PLAN)
    _station_in_use(saved_roles_file, {"ego": "head", "wrist_left": "left_wrist"})
    assert ss.main(three._argv(three._profile(tmp_path, head_alone_with_a_wrist), roles=[])) == 0
    out = capsys.readouterr().out
    assert (
        f"WARNING: the rectification plan switches on wrist_right, {NOT_FILLED}; that camera is not rectified\n"
        in out
    )
    assert "yet; nothing is rectified for" not in out


# --- where the cameras are told apart: the same tab with a station in use and with none -----------------------


@pytest.mark.parametrize("station", [False, True])
def test_the_first_start_names_the_station_tab_whether_or_not_a_station_is_in_use(
    recorded_main, saved_roles_file, tmp_path: Path, capsys, station
):
    if station:
        _station_in_use(saved_roles_file, {})
    assert ss.main([*_argv(tmp_path), "--no-rectify"]) == 0
    assert (
        "'head', 'left_wrist' and 'right_wrist' have no camera role and are published as received: identify the "
        "cameras on the page's Settings, Station tab, then start the stack again to apply the roles\n"
    ) in capsys.readouterr().out


# --- --stream-role --------------------------------------------------------------------------------------------


def test_stream_role_is_saved_as_the_camera_setup_when_no_role_is_saved_yet(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS, "--no-rectify"]) == 0
    assert read_assignment(saved_roles_file).roles == ROLES
    assert (
        "--stream-role: saved 'head' as ego, 'left_wrist' as wrist_left, 'right_wrist' as wrist_right as camera "
        f"roles of the camera setup; {ON_THE_PAGE} shows and changes them, and --stream-role is not needed at "
        "the next start\n"
    ) in capsys.readouterr().out


def test_stream_role_is_saved_into_the_station_in_use_and_only_for_the_roles_that_are_free(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    _station_in_use(saved_roles_file, {"ego": "head"})
    told = ["--stream-role", "head=ego", "--stream-role", "right_wrist=wrist_right"]
    assert ss.main([*_argv(tmp_path), *told, "--no-rectify"]) == 0
    assert read_assignment(saved_roles_file).roles == {
        "ego": "head",
        "wrist_left": None,
        "wrist_right": "right_wrist",
    }
    assert "--stream-role: saved 'right_wrist' as wrist_right as camera roles of station 'Bench A'; " in (
        capsys.readouterr().out
    )


def test_stream_role_that_says_what_is_saved_changes_nothing_and_is_not_needed(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    _station_in_use(saved_roles_file, ROLES)
    before = station_store_path(saved_roles_file).read_bytes()
    assert ss.main([*_argv(tmp_path), *three.ROLE_ARGS, "--no-rectify"]) == 0
    assert station_store_path(saved_roles_file).read_bytes() == before
    assert "--stream-role: saved" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "told",
    [
        # The wrists the other way round than the station has them.
        ["--stream-role", "left_wrist=wrist_right"],
        # A role the station gives to another camera.
        ["--stream-role", "right_wrist=ego"],
    ],
)
def test_stream_role_that_contradicts_the_saved_roles_stops_the_start_and_changes_nothing(
    recorded_main, saved_roles_file, tmp_path: Path, capsys, told
):
    _station_in_use(saved_roles_file, ROLES)
    before = station_store_path(saved_roles_file).read_bytes()
    refused = three._refused(recorded_main, capsys, [*_argv(tmp_path), *told])
    stream, role = told[1].split("=")
    assert refused == (
        f"error: --stream-role says '{stream}' as {role}, and station 'Bench A' assigns 'head' as ego, "
        "'left_wrist' as wrist_left, 'right_wrist' as wrist_right; start without --stream-role to use the saved "
        f"roles, or change them on {ON_THE_PAGE}\n"
    )
    assert station_store_path(saved_roles_file).read_bytes() == before


def test_stream_role_against_roles_that_name_no_bridged_stream_says_so(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    _station_in_use(saved_roles_file, {"ego": "oak"})
    refused = three._refused(recorded_main, capsys, [*_argv(tmp_path), "--stream-role", "head=ego"])
    assert "--stream-role says 'head' as ego, and station 'Bench A' assigns no stream; " in refused


def test_stream_role_that_cannot_be_saved_stops_the_start(
    recorded_main, saved_roles_file, tmp_path: Path, capsys, monkeypatch
):
    def fails(*_):
        raise AssignmentUnreadable("the camera roles cannot be saved (Permission denied)")

    monkeypatch.setattr(ss, "write_assignment", fails)
    refused = three._refused(recorded_main, capsys, [*_argv(tmp_path), *three.ROLE_ARGS])
    assert refused == (
        "error: the camera roles cannot be saved (Permission denied); start without --stream-role and assign the "
        f"cameras on {ON_THE_PAGE}\n"
    )


# --- saved roles that cannot be read --------------------------------------------------------------------------


def test_saved_roles_that_cannot_be_read_give_no_stream_a_role_and_the_stack_still_starts(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    station_store_path(saved_roles_file).parent.mkdir(parents=True)
    station_store_path(saved_roles_file).write_text("{")
    assert ss.main([*_argv(tmp_path), "--no-rectify"]) == 0
    out = capsys.readouterr().out
    assert (
        "WARNING: the saved camera roles cannot be read (the station registry is not valid JSON); no stream is "
        "given a camera role from them\n"
    ) in out
    assert "--stream head=sensing-head:2" in _bridge(recorded_main)
    assert {name: camera.role for name, camera in _state(recorded_main).cameras.items()} == dict.fromkeys(
        ["head", "left_wrist", "right_wrist"]
    )


def test_stream_role_is_refused_while_the_saved_roles_cannot_be_read(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    station_store_path(saved_roles_file).parent.mkdir(parents=True)
    station_store_path(saved_roles_file).write_text("{")
    refused = three._refused(recorded_main, capsys, [*_argv(tmp_path), *three.ROLE_ARGS])
    assert refused == (
        "error: the saved camera roles cannot be read (the station registry is not valid JSON), so --stream-role "
        f"cannot be held against them; start without --stream-role and repair the stations on {ON_THE_PAGE}\n"
    )


# --- one stream, as before ------------------------------------------------------------------------------------


def test_a_one_stream_start_with_nothing_saved_is_the_head_camera_and_saves_nothing(
    recorded_main, saved_roles_file, capsys
):
    assert ss.main([*one_camera.ORIN_ARGV, *one_camera.CAMERA_ARGS]) == 0
    state = _state(recorded_main)
    ((name, camera),) = state.cameras.items()
    assert (camera.role, state.devices, state.capture_backend) == ("ego", {name: "0"}, "sipl")
    assert f"--stream {name}=sensing-{name}:" in _bridge(recorded_main)
    assert not saved_roles_file.exists() and not station_store_path(saved_roles_file).exists()
    assert "no camera role" not in capsys.readouterr().out


def test_a_one_stream_start_takes_the_role_the_station_gives_its_stream_and_keeps_its_own_track(
    recorded_main, saved_roles_file
):
    (name,) = [
        stream["id"] for stream in one_camera.yaml.safe_load(ss.DEFAULT_SENDER_CONFIG.read_text())["streams"]
    ]
    _station_in_use(saved_roles_file, {"wrist_left": name})
    assert ss.main([*one_camera.ORIN_ARGV, *one_camera.CAMERA_ARGS]) == 0
    assert _state(recorded_main).cameras[name].role == "wrist_left"
    assert f"--stream {name}=sensing-{name}:" in _bridge(recorded_main)


def test_a_one_stream_start_is_no_head_camera_when_the_station_names_another_camera_as_its_head(
    recorded_main, station_calibration, saved_roles_file, capsys
):
    one_camera._calibrate(station_calibration)
    one_camera._save_plan(station_calibration, {"ego": one_camera._entry()})
    _station_in_use(saved_roles_file, {"ego": "oak"})
    assert ss.main([*one_camera.ORIN_ARGV, *one_camera.CAMERA_ARGS]) == 0
    (camera,) = _state(recorded_main).cameras.values()
    assert camera.role is None and not camera.rectified
    out = capsys.readouterr().out
    assert "published as received; no rectification is switched on for it" in out
    assert " has no camera role and is published as received: identify the cameras on " in out


# --- starts that bridge nothing, and the mock -----------------------------------------------------------------


def test_without_the_camera_chain_nothing_is_read_or_saved_and_the_values_are_still_checked(
    recorded_main, saved_roles_file, tmp_path: Path, capsys
):
    station_store_path(saved_roles_file).parent.mkdir(parents=True)
    station_store_path(saved_roles_file).write_text("{")
    profile = three._profile(tmp_path)
    assert ss.main(["--mock", "--sender-config", str(profile), *three.ROLE_ARGS]) == 0
    assert station_store_path(saved_roles_file).read_text() == "{" and not saved_roles_file.exists()
    assert ss.main(["--mock", "--sender-config", str(profile), "--stream-role", "head=chest"]) == 1
    assert "--stream-role needs STREAM=ROLE" in capsys.readouterr().err


def test_the_mock_chain_reports_no_device_since_no_camera_is_behind_its_streams(
    recorded_main, saved_roles_file, tmp_path: Path
):
    sender = tmp_path / "mock_sender.py"
    sender.write_text("")
    argv = ["--mock", "--bridge", "b", "--livekit-server", "l", "--mock-sender", str(sender)]
    assert ss.main([*argv, "--sender-config", str(three._profile(tmp_path))]) == 0
    state = _state(recorded_main)
    assert state.capture_backend is None and state.devices == {} and len(state.cameras) == 3


def test_the_streams_state_file_states_each_device_and_the_backend_they_are_numbered_by(
    recorded_main, saved_roles_file, tmp_path: Path
):
    assert ss.main(_argv(tmp_path)) == 0
    written = json.loads((recorded_main.workdir / ss.STREAMS_STATE_FILE).read_text())
    assert written["sender"] == {
        "capture_backend": "sipl",
        "devices": {"head": "0", "left_wrist": "1", "right_wrist": "2"},
    }


def test_the_help_says_where_the_roles_are_saved_and_what_stream_role_is_for(capsys):
    with pytest.raises(SystemExit):
        ss.parse_args(["--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert "it is saved where the page's Station tab shows and changes the roles" in said
    assert "a start is refused when it contradicts the saved roles" in said
    # The tab holds the roles with a station in use and with none, and only a start that goes ahead saves.
    assert "(with the station in use, or with none in its Camera setup), by a start that is not refused" in said
    assert "or when saving it would move a camera's lens file, which only the page does" in said


def test_the_example_profile_no_longer_tells_its_reader_to_pass_the_roles_at_every_start():
    said = " ".join(line.lstrip("# ") for line in three.EXAMPLE_PROFILE.read_text().splitlines())
    assert "--stream-role" not in said
    assert "Settings, Station tab" in said
