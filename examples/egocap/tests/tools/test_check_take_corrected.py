# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from egocap.calibration.rectification_files import RECORD_MISSING, RECORD_UNREADABLE, TAKE_OUTSIDE_SESSION

EGOCAP = Path(__file__).resolve().parents[2]
TOOL = EGOCAP / "tools" / "check_take_corrected.py"
# tools/ is a plain scripts directory, not a package.
sys.path.insert(0, str(EGOCAP / "tools"))

import check_take_corrected as checker  # noqa: E402

HEAD, LEFT, RIGHT = "head_camera", "left_wrist_camera", "right_wrist_camera"
#: The corrected camera of a run as its record states it, as far as the checker reads it.
FISHEYE = {"rectified": True, "image_size_wh": [640, 480], "source_model": "fisheye"}
PINHOLE = {"rectified": True, "image_size_wh": [960, 720], "source_model": "pinhole"}


def take(session: Path, index: int = 0, cameras: tuple[str, ...] = (HEAD, LEFT, RIGHT)) -> Path:
    """A finished take with a video for each camera, in a session folder that carries the recorder's mark."""
    (session / ".recording").mkdir(parents=True, exist_ok=True)
    episode = session / f"episode_{index}"
    episode.mkdir()
    for camera in cameras:
        (episode / f"{camera}.mp4").write_bytes(b"video")
    return episode


def record(holder: Path, cameras: dict) -> None:
    (holder / "rectification.json").write_text(json.dumps({"version": 1, "cameras": cameras}))


def run(*folders: Path) -> tuple[int, list[str], str]:
    """The checker's exit status, the lines it printed and what it wrote to the error stream."""
    out, err = io.StringIO(), io.StringIO()
    status = checker.main([str(folder) for folder in folders], out, err)
    return status, out.getvalue().splitlines(), err.getvalue()


def snapshot(root: Path) -> dict[str, tuple[int, int, bytes | None]]:
    """Every file and folder under a tree with its size, change time and content."""
    return {
        str(path.relative_to(root)): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            path.read_bytes() if path.is_file() else None,
        )
        for path in sorted(root.rglob("*"))
    }


def test_a_take_whose_cameras_were_all_recorded_corrected_passes_and_says_size_and_lens(tmp_path):
    session = tmp_path / "session_a"
    episode = take(session)
    record(session, {HEAD: FISHEYE, LEFT: PINHOLE, RIGHT: FISHEYE})
    status, lines, errors = run(episode)
    assert (status, errors) == (0, "")
    assert lines == [
        "session_a/episode_0",
        "  head_camera: CORRECTED to 640x480, from a fisheye lens",
        "  left_wrist_camera: CORRECTED to 960x720, from a pinhole lens",
        "  right_wrist_camera: CORRECTED to 640x480, from a fisheye lens",
        "Every camera of 1 take was recorded corrected (3 checked).",
    ]


def test_a_camera_recorded_as_received_fails_the_take_and_is_named(tmp_path):
    session = tmp_path / "session_a"
    episode = take(session)
    record(session, {HEAD: FISHEYE})
    status, lines, _errors = run(episode)
    assert status == 1
    assert lines == [
        "session_a/episode_0",
        "  head_camera: CORRECTED to 640x480, from a fisheye lens",
        "  left_wrist_camera: NOT CORRECTED (recorded as received)",
        "  right_wrist_camera: NOT CORRECTED (recorded as received)",
        "2 of 3 camera videos in 1 take are not known to be corrected.",
    ]


def test_a_session_without_a_record_was_recorded_as_received(tmp_path):
    episode = take(tmp_path / "session_a", cameras=(HEAD,))
    status, lines, _errors = run(episode)
    assert status == 1
    assert lines[1] == "  head_camera: NOT CORRECTED (recorded as received)"


def test_a_session_folder_checks_every_finished_take_in_it_in_the_order_recorded(tmp_path):
    session = tmp_path / "session_a"
    for index in (10, 2, 0):
        take(session, index, cameras=(HEAD,))
    # Neither a take being written nor a folder of another name is a finished take.
    (session / "episode_3.pending").mkdir()
    (session / "notes").mkdir()
    (session / "episode_7").write_text("a file named like a take")
    record(session, {HEAD: FISHEYE})
    status, lines, _errors = run(session)
    assert status == 0
    assert [line for line in lines if not line.startswith(" ")] == [
        "session_a/episode_0",
        "session_a/episode_2",
        "session_a/episode_10",
        "Every camera of 3 takes was recorded corrected (3 checked).",
    ]


def test_one_uncorrected_camera_in_any_take_given_fails_the_whole_check(tmp_path):
    corrected, plain = tmp_path / "session_a", tmp_path / "session_b"
    first, second = take(corrected, cameras=(HEAD,)), take(plain, cameras=(HEAD,))
    record(corrected, {HEAD: FISHEYE})
    assert run(first)[0] == 0
    status, lines, _errors = run(first, second)
    assert status == 1
    assert lines[-1] == "1 of 2 camera videos in 2 takes are not known to be corrected."


def test_an_offline_corrected_copy_is_read_by_the_record_it_keeps_inside_the_take(tmp_path):
    episode = tmp_path / "session_a_rectified" / "episode_0"
    episode.mkdir(parents=True)
    for camera in (HEAD, LEFT):
        (episode / f"{camera}.mp4").write_bytes(b"video")
    record(episode, {HEAD: FISHEYE, LEFT: {"rectified": False, "reason": "no camera role was given"}})
    status, lines, _errors = run(episode)
    assert status == 1
    assert lines[1:3] == [
        "  head_camera: CORRECTED to 640x480, from a fisheye lens",
        "  left_wrist_camera: NOT CORRECTED (recorded as received)",
    ]


@pytest.mark.parametrize("content", ["{not json", "[]", '{"cameras": ["head_camera"]}'])
def test_a_record_that_cannot_be_read_is_unknown_and_never_passes(tmp_path, content):
    session = tmp_path / "session_a"
    episode = take(session, cameras=(HEAD,))
    (session / "rectification.json").write_text(content)
    status, lines, _errors = run(episode)
    assert status == 1
    assert lines[1] == f"  head_camera: UNKNOWN: {RECORD_UNREADABLE}"


def test_a_take_outside_its_session_or_whose_session_lost_its_record_is_unknown(tmp_path):
    loose = tmp_path / "copied" / "episode_0"
    loose.mkdir(parents=True)
    (loose / f"{HEAD}.mp4").write_bytes(b"video")
    status, lines, _errors = run(loose)
    assert (status, lines[1]) == (1, f"  head_camera: UNKNOWN: {TAKE_OUTSIDE_SESSION}")
    session = tmp_path / "session_a"
    episode = take(session, cameras=(HEAD,))
    (session / "head_camera_lens_intrinsics.json").write_text("{}")
    status, lines, _errors = run(episode)
    assert (status, lines[1]) == (1, f"  head_camera: UNKNOWN: {RECORD_MISSING}")


def test_a_corrected_camera_whose_record_states_no_size_or_lens_says_so(tmp_path):
    session = tmp_path / "session_a"
    episode = take(session, cameras=(HEAD, LEFT))
    record(session, {HEAD: True, LEFT: {"image_size_wh": [640, "480"], "source_model": ""}})
    status, lines, _errors = run(episode)
    stated_nothing = (
        "CORRECTED to a size its record does not state, from a lens whose model its record does not state"
    )
    assert status == 0
    assert lines[1:3] == [f"  head_camera: {stated_nothing}", f"  left_wrist_camera: {stated_nothing}"]


def test_a_folder_that_is_no_take_is_refused_with_its_own_status_and_nothing_is_said_of_any_take(tmp_path):
    session = tmp_path / "session_a"
    episode = take(session, cameras=(HEAD,))
    record(session, {HEAD: FISHEYE})
    empty = tmp_path / "empty"
    empty.mkdir()
    assert run(empty) == (2, [], f"error: {empty} is not a take (episode_N) and holds no finished take\n")
    missing = tmp_path / "nowhere"
    assert run(missing) == (2, [], f"error: {missing} is not a folder\n")
    assert run(episode / f"{HEAD}.mp4")[0] == 2
    # A folder named like a take that holds no video, alone or in a session.
    bare = tmp_path / "session_b" / "episode_0"
    bare.mkdir(parents=True)
    assert run(bare) == (2, [], "error: episode_0 holds no camera video (<camera>.mp4), so it is not a take\n")
    assert run(bare.parent)[0] == 2
    # A good take given beside a folder that is none: no partial answer.
    assert run(episode, empty)[:2] == (2, [])


def test_a_folder_that_cannot_be_listed_is_refused_without_its_path(tmp_path, monkeypatch):
    session = tmp_path / "session_a"
    take(session, cameras=(HEAD,))

    def unlistable(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(Path, "iterdir", unlistable)
    assert run(session) == (2, [], "error: a folder given could not be read (PermissionError)\n")


def test_a_take_given_by_a_relative_name_is_still_named_with_its_session(tmp_path, monkeypatch):
    session = tmp_path / "session_a"
    take(session, cameras=(HEAD,))
    record(session, {HEAD: FISHEYE})
    monkeypatch.chdir(session)
    assert run(Path("episode_0"))[1][0] == "session_a/episode_0"


def test_the_check_writes_nothing_and_changes_no_file(tmp_path):
    session = tmp_path / "session_a"
    take(session)
    take(session, 1)
    record(session, {HEAD: FISHEYE})
    before = snapshot(tmp_path)
    assert run(session)[0] == 1
    assert snapshot(tmp_path) == before


def test_the_command_runs_as_a_script_with_the_exit_status_and_a_help_that_says_what_it_does(tmp_path):
    session = tmp_path / "session_a"
    episode = take(session, cameras=(HEAD,))
    record(session, {HEAD: FISHEYE})

    def script(*arguments: str) -> subprocess.CompletedProcess:
        command = [sys.executable, str(TOOL), *arguments]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    passed = script(str(episode))
    assert passed.returncode == 0 and "head_camera: CORRECTED to 640x480, from a fisheye lens" in passed.stdout
    (session / "rectification.json").unlink()
    assert script(str(episode)).returncode == 1
    refused = script(str(tmp_path))
    assert refused.returncode == 2 and refused.stdout == "" and refused.stderr.startswith("error: ")
    assert script().returncode == 2
    said = " ".join(script("--help").stdout.split())
    assert "whether each camera's video was recorded corrected" in said
    assert "Reads only: nothing is written" in said
    assert "0 when every camera of every take given is corrected, 1 when any is not" in said
    assert "2 when a folder given is neither a finished take nor a session that holds one" in said
    assert os.access(TOOL, os.X_OK)
