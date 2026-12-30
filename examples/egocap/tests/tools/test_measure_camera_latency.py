# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# The camera latency tool run on a take of a simulated display: no screen and no camera is used.

from __future__ import annotations

import importlib.util
import json
import logging
import socket
import sys
from pathlib import Path

import pytest

from egocap.calibration import station_store
from egocap.calibration.files import CAMERA_LATENCY, LEFT_WRIST_INTRINSICS, SESSION_CAMERA_ROLES

EGOCAP = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    # Neither the tools directory nor the library's test helpers are packages, so each is loaded by its path.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cli = _load("measure_camera_latency_under_test", EGOCAP / "recording" / "tools" / "measure_camera_latency.py")
scenes = _load("measure_camera_latency_scenes", EGOCAP / "tests" / "recording" / "unit" / "timecode_scenes.py")

LATENCY_S, WRIST_EXTRA_S, DISPLAY_LAG_S = 0.035, 0.012, 0.021
REFRESH_S = 1 / 75


@pytest.fixture(scope="module")
def episode(tmp_path_factory) -> Path:
    def camera(latency_s, frames=150, **view):
        filmed = {"latency_s": latency_s, "fps": 59.3, "exposure_s": 0.004, "frames": frames, "start_s": 5000.0}
        return {**filmed, "view": view} if view else filmed

    cameras = {
        "head": camera(LATENCY_S, scale=0.9),
        "wrist": camera(LATENCY_S + WRIST_EXTRA_S, scale=0.9, angle=10.0),
        "away": camera(LATENCY_S, frames=70),
    }
    session = tmp_path_factory.mktemp("recordings") / "session"
    return scenes.write_take(session / "episode_0", cameras, refresh_s=REFRESH_S, display_lag_s=DISPLAY_LAG_S)


def run(capsys, *argv) -> tuple[int, str, str]:
    status = cli.main([str(part) for part in argv])
    out, err = capsys.readouterr()
    return status, out, err


def test_each_camera_named_is_measured_and_the_wrist_is_placed_against_the_head(episode, capsys):
    status, out, err = run(capsys, "measure", episode, "--camera", "ego=head", "--camera", "wrist_left=wrist")
    assert status == 0
    assert "head camera (head): frames are stamped 5" in out and "75 Hz display's refresh" in out
    assert "uncertain by about" in out and "covering" in out and ", within " not in out
    assert "that figure holds the display's own lag" in out
    assert "left wrist camera (wrist) stamps its frames +1" in out and "ms later than the head camera" in out
    assert "head: 150 of 150 frames" in err and "Installed" not in out


def test_a_stated_display_lag_is_taken_off_the_latency_reported(episode, capsys):
    status, out, _ = run(capsys, "measure", episode, "--camera", "ego=head", "--display-lag-ms", "21")
    assert status == 0 and "camera latency 3" in out and "with the display's 21.0 ms taken off" in out


def test_an_install_writes_the_figures_into_the_calibration_directory_under_the_operators_name(
    episode, tmp_path, capsys
):
    directory = tmp_path / "calibration"
    status, out, _ = run(
        capsys,
        "measure",
        episode,
        "--camera",
        "ego=head",
        "--camera",
        "wrist_left=wrist",
        "--calibration-dir",
        directory,
        "--install",
        "--operator",
        "Alex Example",
    )
    assert status == 0
    assert f"Installed: {CAMERA_LATENCY} in {directory} (head camera, left wrist camera)" in out
    roles = json.loads((directory / CAMERA_LATENCY).read_text())["roles"]
    assert roles["ego"]["camera"] == "head" and roles["wrist_left"]["camera"] == "wrist"
    assert roles["ego"]["run"] == roles["wrist_left"]["run"]
    assert roles["wrist_left"]["measured_s"] - roles["ego"]["measured_s"] == pytest.approx(
        WRIST_EXTRA_S, abs=0.0015
    )
    assert station_store.ledger(directory)[station_store.CAMERA_LATENCY_KIND]["operator"] == "Alex_Example"
    assert "Not used" not in out


def test_an_install_that_leaves_a_wrist_figure_of_another_run_says_the_aligner_no_longer_uses_it(
    episode, tmp_path, capsys
):
    install = ("--calibration-dir", tmp_path, "--install", "--operator", "Alex")
    both = ("--camera", "ego=head", "--camera", "wrist_left=wrist")
    assert run(capsys, "measure", episode, *both, *install)[0] == 0
    # The head camera alone, measured again: the wrist camera's figure stays, from the earlier run.
    status, out, _ = run(capsys, "measure", episode, "--camera", "ego=head", *install)
    assert status == 0 and "Installed:" in out
    assert (
        f"Not used: the left wrist camera's figure in {CAMERA_LATENCY} and the head camera's are not of one" in out
    )
    assert "it gets what the head camera gets" in out
    roles = json.loads((tmp_path / CAMERA_LATENCY).read_text())["roles"]
    assert roles["ego"]["run"] != roles["wrist_left"]["run"]


def test_an_install_of_a_wrist_camera_with_no_head_figure_in_the_file_says_what_is_missing(
    episode, tmp_path, capsys
):
    status, out, _ = run(
        capsys, "measure", episode, "--camera", "wrist_left=wrist", "--calibration-dir", tmp_path, "--install",
        "--operator", "Alex",
    )  # fmt: skip
    assert status == 0
    assert f"Not used: the left wrist camera's figure in {CAMERA_LATENCY} has no figure for the head camera" in out
    assert "are not of one run" not in out


def test_an_entry_edited_out_of_the_limits_is_said_to_be_so_after_an_install(episode, tmp_path, capsys):
    install = ("--calibration-dir", tmp_path, "--install", "--operator", "Alex")
    assert (
        run(capsys, "measure", episode, "--camera", "ego=head", "--camera", "wrist_left=wrist", *install)[0] == 0
    )
    record = json.loads((tmp_path / CAMERA_LATENCY).read_text())
    record["roles"]["wrist_left"]["uncertainty_s"] = 0.5
    (tmp_path / CAMERA_LATENCY).write_text(json.dumps(record))
    status, out, _ = run(capsys, "measure", episode, "--camera", "ego=head", *install)
    assert status == 0
    assert f"Not used: the left wrist camera's figure in {CAMERA_LATENCY} is outside the limits" in out


def _linked_into_a_session(episode: Path, session: Path, roles: dict) -> Path:
    # The same take, linked into a session of its own that states the camera roles it was recorded with.
    session.mkdir()
    (session / "config.yaml").write_text("sources: []\n")
    (session / SESSION_CAMERA_ROLES).write_text(json.dumps({"version": 1, "camera_roles": roles}))
    (session / "episode_0").symlink_to(episode)
    return session / "episode_0"


@pytest.mark.parametrize(
    ("named", "said"),
    [
        (
            ["wrist_left=head"],
            "the take's session recorded 'wrist' as its left wrist camera, and --camera names 'head' in that role",
        ),
        (
            ["wrist_right=wrist"],
            "the take's session recorded 'wrist' as its left wrist camera, and --camera names it as the right "
            "wrist camera",
        ),
        (
            ["ego=wrist", "wrist_left=head"],
            "the take's session recorded 'head' as its head camera, and --camera names 'wrist' in that role",
        ),
    ],
)
def test_roles_that_the_takes_own_session_gave_to_other_cameras_are_refused_before_anything_is_measured(
    episode, tmp_path, capsys, named, said
):
    take = _linked_into_a_session(episode, tmp_path / "session", {"ego": "head", "wrist_left": "wrist"})
    cameras = [part for name in named for part in ("--camera", name)]
    status, out, err = run(
        capsys, "measure", take, *cameras, "--calibration-dir", tmp_path / "calibration", "--install",
        "--operator", "Alex",
    )  # fmt: skip
    assert status == 1 and out == "" and f"Not measured: {said}" in err
    assert "frames" not in err and not (tmp_path / "calibration").exists()


def test_roles_that_agree_with_the_takes_session_and_a_role_it_left_empty_are_measured(episode, tmp_path, capsys):
    take = _linked_into_a_session(episode, tmp_path / "session", {"ego": "head", "wrist_right": None})
    status, out, _ = run(capsys, "measure", take, "--camera", "ego=head", "--camera", "wrist_right=wrist")
    assert status == 0 and "right wrist camera (wrist) stamps its frames +1" in out


def test_a_camera_that_gives_no_figure_is_told_what_to_change_and_the_others_are_still_installed(
    episode, tmp_path, capsys
):
    status, out, _ = run(
        capsys,
        "measure",
        episode,
        "--camera",
        "ego=head",
        "--camera",
        "wrist_right=away",
        "--camera",
        "wrist_left=absent",
        "--calibration-dir",
        tmp_path,
        "--install",
        "--operator",
        "Alex",
    )
    assert status == 1
    assert "Not measured: right wrist camera (away): The time code was read in 0 of 70 pictures" in out
    assert "Move the camera closer" in out
    assert "Not measured: left wrist camera (absent): camera 'absent' is not in this take" in out
    assert set(json.loads((tmp_path / CAMERA_LATENCY).read_text())["roles"]) == {"ego"}


def test_with_no_camera_measured_nothing_is_installed(episode, tmp_path, capsys):
    status, out, _ = run(
        capsys, "measure", episode, "--camera", "ego=away", "--calibration-dir", tmp_path, "--install",
        "--operator", "Alex",
    )  # fmt: skip
    assert status == 1 and "Not measured" in out and not list(tmp_path.iterdir())


def test_wrist_cameras_measured_without_the_head_camera_are_said_not_to_be_used(episode, capsys):
    status, out, _ = run(capsys, "measure", episode, "--camera", "wrist_left=wrist")
    assert status == 0 and "The head camera was not measured in this run" in out


def test_a_role_whose_lens_file_names_another_camera_is_not_installed(episode, tmp_path, capsys):
    (tmp_path / LEFT_WRIST_INTRINSICS).write_text(json.dumps({"camera": "another"}))
    status, out, _ = run(
        capsys, "measure", episode, "--camera", "wrist_left=wrist", "--calibration-dir", tmp_path, "--install",
        "--operator", "Alex",
    )  # fmt: skip
    assert status == 1 and not (tmp_path / CAMERA_LATENCY).exists()
    assert f"Not installed: {CAMERA_LATENCY}: {LEFT_WRIST_INTRINSICS} names camera 'another'" in out


def test_a_calibration_directory_that_cannot_be_written_is_said_in_one_line(episode, tmp_path, capsys):
    (tmp_path / "calibration").write_text("a file where the directory should be")
    status, out, _ = run(
        capsys, "measure", episode, "--camera", "ego=head", "--calibration-dir", tmp_path / "calibration",
        "--install", "--operator", "Alex",
    )  # fmt: skip
    assert status == 1 and f"Not installed: {CAMERA_LATENCY}: " in out and "Traceback" not in out


def test_an_install_into_the_takes_own_session_is_refused_before_anything_is_measured(episode, capsys):
    before = sorted(path.name for path in episode.parent.iterdir())
    status, out, err = run(
        capsys, "measure", episode, "--camera", "ego=head", "--calibration-dir", episode.parent, "--install",
        "--operator", "Alex",
    )  # fmt: skip
    assert status == 1 and out == ""
    assert "--install would write into the recorded session the take lies in" in err
    assert sorted(path.name for path in episode.parent.iterdir()) == before


def test_a_directory_that_is_no_take_is_refused(tmp_path, capsys):
    status, _, err = run(capsys, "measure", tmp_path, "--camera", "ego=head")
    assert status == 1 and "Not measured: the take could not be opened" in err


@pytest.mark.parametrize(
    ("argv", "said"),
    [
        (["--camera", "ego=head", "--install"], "--install needs --operator NAME"),
        (["--camera", "ego=head", "--camera", "ego=wrist"], "names each role and each camera once"),
        (["--camera", "ego=head", "--camera", "wrist_left=head"], "names each role and each camera once"),
        (["--camera", "third=head"], "expected ROLE=NAME"),
        (["--camera", "ego="], "expected ROLE=NAME"),
        (["--camera", "ego=head", "--display-lag-ms", "soon"], "expected milliseconds from 0 to 500"),
        (["--camera", "ego=head", "--display-lag-ms", "-1"], "expected milliseconds from 0 to 500"),
        (["--camera", "ego=head", "--display-lag-ms", "nan"], "expected milliseconds from 0 to 500"),
    ],
)
def test_an_argument_that_cannot_be_used_is_an_argument_error(episode, capsys, argv, said):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["measure", str(episode), *argv])
    assert stopped.value.code == 2 and said in capsys.readouterr().err


def test_verbose_shows_the_librarys_log_and_leaves_logging_as_it_was(episode, capsys):
    shown = logging.getLogger("isaaccapture.egocap")
    handlers, level = list(shown.handlers), shown.level
    status, _, err = run(capsys, "measure", episode, "--camera", "wrist_left=wrist", "--verbose")
    assert status == 0
    assert shown.handlers == handlers and shown.level == level
    assert "Traceback" not in err


class _Interrupted:
    """A server that is interrupted as soon as it serves."""

    server_address = ("127.0.0.1", 4321)
    closed = False

    def serve_forever(self):
        raise KeyboardInterrupt

    def server_close(self):
        self.closed = True


def test_the_display_serves_at_this_computer_alone_until_interrupted_and_closes(monkeypatch, capsys):
    asked, server = [], _Interrupted()
    monkeypatch.setattr(cli.timecode_display, "serve", lambda host, port: asked.append((host, port)) or server)
    status, out, _ = run(capsys, "display")
    assert status == 0 and asked == [("127.0.0.1", 8791)] and server.closed
    assert "Showing the time code at http://127.0.0.1:4321/" in out


@pytest.mark.parametrize("port", ["70000", "-1", "http"])
def test_a_port_that_is_none_is_an_argument_error_in_one_line(capsys, port):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["display", "--port", port])
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "expected a port from 0 to 65535" in err and "Traceback" not in err


def test_the_help_says_what_serving_at_another_address_hands_out(capsys):
    with pytest.raises(SystemExit):
        cli.main(["display", "--help"])
    assert "with no login" in " ".join(capsys.readouterr().out.split())


def test_a_port_that_is_taken_is_said_in_one_line(capsys):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        status, _, err = run(capsys, "display", "--port", taken.getsockname()[1])
    assert status == 1 and "the page could not be served at 127.0.0.1 port" in err
