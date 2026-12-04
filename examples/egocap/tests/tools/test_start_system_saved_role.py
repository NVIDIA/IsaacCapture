# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The launcher and the station's saved camera roles, for the one stream it bridges."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import test_start_system as one_camera

from egocap.calibration.rectification_files import read_streams_state
from egocap_web.camera_assignment import read_assignment
from egocap_web.stations import StationRegistry, StationStore, station_store_path

ss = one_camera.ss
recorded_main = one_camera.recorded_main
station_calibration = one_camera.station_calibration

ON_THE_PAGE = "the page's Settings, Station tab"
START = [*one_camera.ORIN_ARGV, *one_camera.CAMERA_ARGS]


def _stream() -> str:
    """The id of the default profile's stream."""
    (name,) = [
        stream["id"] for stream in one_camera.yaml.safe_load(ss.DEFAULT_SENDER_CONFIG.read_text())["streams"]
    ]
    return name


def _station_in_use(settings: Path, roles: dict) -> None:
    registry = StationRegistry().added({"name": "Bench A", "camera_roles": roles})
    StationStore(station_store_path(settings)).save(registry.selecting(registry.stations[0].station_id))


def _state(recorded):
    return read_streams_state(recorded.workdir / ss.STREAMS_STATE_FILE)


def _refused(recorded, capsys, argv) -> str:
    """Run a start that must be stopped; returns what it said, having deployed and started nothing."""
    assert ss.main(argv) == 1
    assert recorded.children == [] and recorded.deploys == []
    assert not (recorded.workdir / ss.STREAMS_STATE_FILE).exists()
    return capsys.readouterr().err


def test_a_start_with_nothing_saved_is_the_head_camera_and_saves_nothing(recorded_main, saved_roles_file, capsys):
    assert ss.main(START) == 0
    state = _state(recorded_main)
    ((name, camera),) = state.cameras.items()
    assert (camera.role, state.devices, state.capture_backend) == ("ego", {name: "0"}, "sipl")
    assert "=sensing-head:" in one_camera._command(recorded_main, "bridge")
    assert not saved_roles_file.exists() and not station_store_path(saved_roles_file).exists()
    assert "no camera role" not in capsys.readouterr().out


def test_the_stream_takes_the_role_the_station_gives_it_and_keeps_the_head_track(recorded_main, saved_roles_file):
    name = _stream()
    _station_in_use(saved_roles_file, {"wrist_left": name})
    assert ss.main(START) == 0
    assert _state(recorded_main).cameras[name].role == "wrist_left"
    assert f"--stream {name}=sensing-head:" in one_camera._command(recorded_main, "bridge")


def test_the_stream_is_no_head_camera_when_the_station_names_another_camera_as_its_head(
    recorded_main, station_calibration, saved_roles_file, capsys
):
    one_camera._calibrate(station_calibration)
    one_camera._save_plan(station_calibration, {"ego": one_camera._entry()})
    _station_in_use(saved_roles_file, {"ego": "oak"})
    assert ss.main(START) == 0
    (camera,) = _state(recorded_main).cameras.values()
    assert camera.role is None and not camera.rectified
    out = capsys.readouterr().out
    assert "published as received; no rectification is switched on for it" in out
    assert (
        f"{_stream()!r} has no camera role and is published as received: identify the cameras on {ON_THE_PAGE}, "
        "then start the stack again to apply the roles\n"
    ) in out


def test_the_backend_is_named_the_file_the_roles_were_read_from(recorded_main, saved_roles_file):
    assert ss.main(START) == 0
    backend = one_camera._child(recorded_main, "backend")
    assert backend.env["EGOCAP_OPERATOR_SETTINGS_FILE"] == str(saved_roles_file)


def test_stream_role_is_saved_once_for_a_station_with_no_saved_roles_and_only_by_a_start_that_goes_ahead(
    recorded_main, saved_roles_file, capsys
):
    name = _stream()
    told = ["--stream-role", f"{name}=wrist_right"]
    # A start that is refused (a role that does not exist beside it) saves nothing.
    assert ss.main([*START, *told, "--stream-role", f"{name}=chest"]) == 1
    assert not saved_roles_file.exists() and not station_store_path(saved_roles_file).exists()
    capsys.readouterr()
    assert ss.main([*START, *told, "--no-rectify"]) == 0
    assert read_assignment(saved_roles_file).roles == {"ego": None, "wrist_left": None, "wrist_right": name}
    assert (
        f"--stream-role: saved {name!r} as wrist_right as camera roles of the camera setup; {ON_THE_PAGE} shows "
        "and changes them, and --stream-role is not needed at the next start\n"
    ) in capsys.readouterr().out
    # The next start reads it with no flag.
    assert ss.main([*START, "--no-rectify"]) == 0
    assert _state(recorded_main).cameras[name].role == "wrist_right"


def test_stream_role_that_contradicts_the_saved_roles_stops_the_start_and_changes_nothing(
    recorded_main, saved_roles_file, capsys
):
    name = _stream()
    _station_in_use(saved_roles_file, {"wrist_left": name})
    before = station_store_path(saved_roles_file).read_bytes()
    refused = _refused(recorded_main, capsys, [*START, "--stream-role", f"{name}=ego"])
    assert refused == (
        f"error: --stream-role says {name!r} as ego, and station 'Bench A' assigns {name!r} as wrist_left; start "
        f"without --stream-role to use the saved roles, or change them on {ON_THE_PAGE}\n"
    )
    assert station_store_path(saved_roles_file).read_bytes() == before


def test_saved_roles_that_cannot_be_read_leave_the_one_stream_the_head_and_stop_a_start_that_passes_the_flag(
    recorded_main, saved_roles_file, capsys
):
    station_store_path(saved_roles_file).parent.mkdir(parents=True)
    station_store_path(saved_roles_file).write_text("{")
    assert ss.main([*START, "--no-rectify"]) == 0
    # Nothing is read from them, and one stream with nothing read is the head camera, as with nothing saved.
    (camera,) = _state(recorded_main).cameras.values()
    assert camera.role == "ego"
    assert "no stream is given a camera role from them" in capsys.readouterr().out
    refused = ss.main([*START, "--stream-role", f"{_stream()}=ego"])
    assert refused == 1
    assert "so --stream-role cannot be held against them" in capsys.readouterr().err
    assert station_store_path(saved_roles_file).read_text() == "{"


@pytest.mark.parametrize("start_ends_it", [True, False])
def test_a_move_of_the_lens_files_that_stands_unfinished_stops_the_start(
    recorded_main, station_calibration, saved_roles_file, monkeypatch, capsys, start_ends_it
):
    sentence = "the lens files are half-way to their new names"
    answer = SimpleNamespace(sentence=sentence, start_ends_it=start_ends_it)
    monkeypatch.setattr(ss, "standing_move", lambda directory: answer)
    refused = _refused(recorded_main, capsys, START)
    assert refused.startswith(f"error: {sentence}")
    # The command that starts the backend alone names this station's own files.
    assert f"EGOCAP_OPERATOR_SETTINGS_FILE={saved_roles_file}" in refused
    assert "uv run uvicorn egocap_web.app:app --app-dir backend" in refused
    assert ("start the page's backend alone once" in refused) is start_ends_it
    assert ("role_change_journal.json, and once it is gone the stack starts again" in refused) is not start_ends_it


def test_the_help_says_where_the_role_is_saved_and_what_stream_role_is_for(capsys):
    with pytest.raises(SystemExit):
        ss.parse_args(["--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert "it is saved where the page's Station tab shows and changes the roles" in said
    assert "a start is refused when it contradicts the saved roles" in said
    assert "(with the station in use, or with none in its Camera setup), by a start that is not refused" in said
    assert "or when saving it would move a camera's lens file, which only the page does" in said
