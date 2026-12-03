# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import os
import re
import shutil
import struct
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from egocap.calibration import provenance, rectify_take, station_store
from egocap.calibration.camera_pipeline import (
    DEFAULT_LAG_SEARCH_S,
    EXTRINSICS_FILE,
    INTRINSICS_FILE,
    PICKS_FILE,
    SUMMARY_FILE,
    CameraCalibrationResult,
)
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    HEAD_LENS_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    load_headset_extrinsics,
    load_intrinsics,
)
from egocap.calibration.grading import grade_calibration
from egocap.calibration.rectification_files import (
    RECORD_UNREADABLE,
    TAKE_OUTSIDE_SESSION,
    TAKE_RECORDED_CORRECTED,
    CameraStream,
    StreamsState,
    declared_divisor,
    lies_in_recorded_session,
)
from egocap.calibration.rectify import OutputGeometry, plan_rectification, read_remap_table, share_text
from egocap.calibration.rectify_take import DEFAULT_QUALITY, RECORD_NAME
from egocap.recording.episode_layout import SESSION_CONFIG_FILE

EGOCAP = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    # Neither the tools directory nor the library's test helpers are packages, so each is loaded by its path.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cli = _load("calibrate_station_under_test", EGOCAP / "recording" / "tools" / "calibrate_station.py")
synthetic = _load(
    "calibrate_station_synthetic", EGOCAP / "tests" / "recording" / "unit" / "calibration_synthetic.py"
)
rectify_helpers = _load(
    "calibrate_station_rectify_helpers", EGOCAP / "tests" / "recording" / "unit" / "calibration_rectify_helpers.py"
)

CAMERA = synthetic.CAMERA
FRAMES = 40
#: The synthetic take's board, as the command line takes it.
BOARD = [
    "--squares",
    "x".join(str(n) for n in synthetic.SPEC.squares),
    "--square-mm",
    str(1000.0 * synthetic.SPEC.square_length_m),
    "--marker-mm",
    str(1000.0 * synthetic.SPEC.marker_length_m),
    "--dictionary",
    synthetic.SPEC.dictionary,
]
#: Every other frame is enough to solve the synthetic take, and halves the scan.
FAST = ["--scan-step", "2"]


def _main(*argv):
    """Run the tool as a command line would; returns its exit status, stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main([str(arg) for arg in argv])
        except SystemExit as stopped:
            code = stopped.code
    return code, out.getvalue(), err.getvalue()


def _camera(take, *argv, role="ego"):
    return _main("camera", take, "--camera", CAMERA, "--role", role, *BOARD, *FAST, *argv)


def _field_of_view(intrinsics):
    """The summary's line on how far out a solve saw the lens, from the angles its record keeps."""
    seen, corner = intrinsics["max_field_angle_deg"], intrinsics["picture_corner_angle_deg"]
    return (
        f"Corners seen out to {seen:.0f} degrees from the axis; the picture's corners lie at {corner:.0f} degrees."
    )


def _files(directory):
    return sorted(str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file())


def _untouched(directory):
    """What a tree holds: every file's size and time, and every name, so that a new empty folder shows too."""
    names = sorted(str(path.relative_to(directory)) for path in directory.rglob("*"))
    return synthetic.tree_snapshot(directory), names


def _programs_on_path(monkeypatch, *programs):
    """Have the tool find exactly these programs on PATH; returns the names it goes on to look for."""
    asked = []

    def which(program):
        asked.append(program)
        return f"/usr/bin/{program}" if program in programs else None

    # Only the tool's own lookup is replaced: the library's writers still find what the machine has.
    monkeypatch.setattr(cli, "shutil", SimpleNamespace(which=which))
    return asked


@pytest.fixture(autouse=True)
def ffmpeg_on_path(monkeypatch):
    # No test here needs the tool to find ffmpeg, and whether the machine has it must not decide what one sees.
    _programs_on_path(monkeypatch, "ffmpeg")


def _recorded_session(directory):
    """Make ``directory`` a session as the recorder leaves one, by a mark the library looks for; returns it.

    A take says whether its video was recorded corrected in its session, so the tools refuse one that lies in
    none: every ordinary take of these tests lies in one.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SESSION_CONFIG_FILE).write_text("meta: {}\n")
    return directory


def _own_take(take, tmp_path, session="station/session"):
    """A copy of the shared take in a session of its own, for a test that damages it or writes beside it."""
    copy = _recorded_session(tmp_path / session) / "episode"
    shutil.copytree(take, copy)
    return copy


@pytest.fixture(scope="module")
def take(tmp_path_factory):
    path = _recorded_session(tmp_path_factory.mktemp("station") / "session") / "episode"
    synthetic.write_episode(path, frames=FRAMES)
    return path


@pytest.fixture(scope="module")
def lagged_take(tmp_path_factory):
    """A take whose frames are stamped 50 ms after they were taken: too far off to solve as recorded."""
    path = _recorded_session(tmp_path_factory.mktemp("lagged") / "session") / "episode"
    synthetic.write_episode(path, frames=30, camera_latency_s=0.05)
    return path


@pytest.fixture(scope="module")
def slightly_lagged_take(tmp_path_factory):
    """A take whose frames are stamped 20 ms after they were taken: it solves as recorded, but badly."""
    path = _recorded_session(tmp_path_factory.mktemp("slightly_lagged") / "session") / "episode"
    synthetic.write_episode(path, frames=FRAMES, camera_latency_s=0.02)
    return path


@pytest.fixture(scope="module")
def head_run(take, tmp_path_factory):
    """One full head-camera solve with install, shared by the tests that look at what it printed and left."""
    root = tmp_path_factory.mktemp("head_run")
    before = synthetic.tree_snapshot(take.parent)
    code, out, err = _camera(
        take,
        "--out",
        root / "review",
        "--calibration-dir",
        root / "calibration",
        "--install",
        "--operator",
        " Sam  Tester ",
    )
    return SimpleNamespace(
        code=code,
        out=out,
        err=err,
        review=root / "review",
        calibration=root / "calibration",
        take_untouched=synthetic.tree_snapshot(take.parent) == before,
    )


@pytest.fixture()
def calibrated(tmp_path):
    """A calibration directory whose head intrinsics pass every rectification gate at the take's image size."""
    directory = tmp_path / "calibration"
    directory.mkdir()
    (directory / HEAD_INTRINSICS).write_text(json.dumps(rectify_helpers.good_record()))
    return directory


def test_a_head_camera_run_solves_both_parts_and_prints_their_numbers_grades_and_install_decisions(head_run):
    assert head_run.code == 0
    out = head_run.out
    assert f"Camera {CAMERA}, role ego, mode both" in out
    assert f"Views: 20 found of {FRAMES} looked for, 20 of {FRAMES} frames scanned" in out

    intrinsics = json.loads((head_run.review / INTRINSICS_FILE).read_text())
    K = intrinsics["K"]
    assert "Intrinsics: excellent" in out
    assert f"fx {K[0][0]:.2f}  fy {K[1][1]:.2f}  cx {K[0][2]:.2f}  cy {K[1][2]:.2f}  (640x480)" in out
    # The lens model is the pinhole one unless another is asked for, and is named beside its coefficients.
    assert len(intrinsics["dist_coeffs"]) == 5 and intrinsics["model"] == "pinhole"
    assert "  pinhole model, distortion " + " ".join(f"{value:+.5f}" for value in intrinsics["dist_coeffs"]) in out
    assert f"RMS {intrinsics['rms_calibrate_camera']:.3f} px from 20 views (0 removed as outliers)" in out
    assert f"  {_field_of_view(intrinsics)}\n" in out

    extrinsics = json.loads((head_run.review / EXTRINSICS_FILE).read_text())
    forward, left, up = (1000.0 * extrinsics["T_headset_camera"][axis][3] for axis in range(3))
    assert "Extrinsics: excellent" in out
    assert f"best solver {extrinsics['best_method']} over {extrinsics['n_views']} views" in out
    assert re.search(r"board position spread \d+\.\d mm, PnP RMS \d+\.\d\d px", out)
    assert f"camera on the headset: {forward:+.1f} mm forward, {left:+.1f} mm left, {up:+.1f} mm up" in out
    # The synthetic camera sits 80 mm forward, 20 mm left and 30 mm down, so the printed axes are the right ones.
    assert abs(forward - 80) < 3 and abs(left - 20) < 3 and abs(up + 30) < 3
    # The lag is looked for unless one is given, and this take has none to find.
    assert "  camera lag 0 ms: no clearly better lag found within 200 ms either way\n" in out
    assert extrinsics["camera_latency_s"] == 0.0 and extrinsics["camera_latency_search"]["half_range_s"] == 0.2

    assert "Overall: excellent" in out
    assert "  may be installed\n" in out and "  may be installed, with this run's intrinsics\n" in out
    assert "not installable" not in out and "  - " not in out


def test_progress_goes_to_stderr_a_line_per_tenth_and_never_into_the_summary(head_run):
    lines = head_run.err.splitlines()
    scanning = [line for line in lines if "Looking for the board" in line]
    assert 2 <= len(scanning) <= 10 and scanning[0].startswith("[")
    stages = [line.split("] ")[1].partition(":")[0] for line in lines]
    assert [stage for i, stage in enumerate(stages) if i == 0 or stage != stages[i - 1]] == [
        "Looking for the board",
        "Solving the intrinsics",
        "Solving the extrinsics",
        "Trying camera lags",
        "Done",
    ]
    # The lags tried are reported as sparingly as the frames scanned.
    assert 1 <= stages.count("Trying camera lags") <= 3 and lines[-2].endswith("Trying camera lags: 41 of 41")
    assert "Looking for the board" not in head_run.out and "Traceback" not in head_run.err


def test_install_writes_both_head_files_archives_them_and_stamps_the_ledger(head_run):
    calibration = head_run.calibration
    assert f"Installed: {HEAD_INTRINSICS} in {calibration}\n" in head_run.out
    assert (
        f"Installed: {HEAD_EXTRINSICS} in {calibration}, with the intrinsics it was solved under\n" in head_run.out
    )
    # What is installed is what the run solved and left for review, readable by the library's own loaders,
    # with what only the install knows beside it: from when it stands, and that it replaced nothing.
    installed = json.loads((calibration / HEAD_INTRINSICS).read_text())
    reviewed = json.loads((head_run.review / INTRINSICS_FILE).read_text())
    assert provenance.without_validity(installed) == reviewed
    assert installed["provenance"]["validity"]["supersedes"] is None
    # One moment for both files, which is the one the ledger notes.
    at = station_store.ledger(calibration)["headset"]["at"]
    assert installed["provenance"]["validity"]["valid_from"] == at
    # Both files state the layout, what solved them, their grade and the rule they were installed under.
    position = json.loads((calibration / HEAD_EXTRINSICS).read_text())
    for record, part in ((installed, "intrinsics"), (position, "extrinsics")):
        stated = provenance.read(record)
        assert (stated["schema_version"], stated["software"], stated["tool"]) == (
            1,
            "egocap",
            "camera_calibration",
        )
        assert stated["grade"] in ("excellent", "acceptable")
        assert stated["valid_from"] == at
    assert provenance.read(installed)["install_rule"].startswith("Intrinsics are installed only when excellent")
    assert provenance.read(position)["install_rule"] == (
        "Extrinsics are installed unless graded bad, and only with the intrinsics they were solved with when "
        "those may be installed."
    )
    assert load_intrinsics(calibration / HEAD_INTRINSICS).image_size_wh == synthetic.SIZE
    assert load_headset_extrinsics(calibration / HEAD_EXTRINSICS).shape == (4, 4)

    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    entry = station_store.ledger(calibration)["headset"]
    # Spelled as the takes and the page's installs spell a name typed with spaces.
    assert entry["operator"] == "Sam_Tester" and entry["date"] == today
    assert entry["files"] == [HEAD_INTRINSICS, HEAD_EXTRINSICS]
    archived = sorted(
        path.name.split("_", 1)[1] for path in (calibration / station_store.HISTORY_DIR / today).iterdir()
    )
    assert archived == [HEAD_EXTRINSICS, HEAD_INTRINSICS]
    assert [item["name"] for item in station_store.installed(calibration) if item["present"]] == [
        HEAD_INTRINSICS,
        HEAD_EXTRINSICS,
    ]


def test_the_review_folder_holds_the_search_the_records_and_the_picked_frames_and_the_take_is_only_read(head_run):
    names = {path.name for path in head_run.review.iterdir()}
    assert {PICKS_FILE, INTRINSICS_FILE, EXTRINSICS_FILE, SUMMARY_FILE} <= names
    assert sum(name.startswith("pick_") and name.endswith(".jpg") for name in names) == 20
    assert f"Review files: {head_run.review}" in head_run.out
    assert head_run.take_untouched


def test_without_install_a_wrist_camera_is_solved_for_intrinsics_and_nothing_is_written_outside_the_review_folder(
    take, tmp_path
):
    before = synthetic.tree_snapshot(take.parent)
    code, out, _ = _camera(
        take, "--out", tmp_path / "review", "--calibration-dir", tmp_path / "calibration", role="wrist_left"
    )
    assert code == 0
    assert f"Camera {CAMERA}, role wrist_left, mode intrinsic" in out
    assert "Intrinsics: excellent" in out and "Extrinsics" not in out and "nstalled:" not in out
    assert [path.name for path in tmp_path.iterdir()] == ["review"]
    assert synthetic.tree_snapshot(take.parent) == before


def test_a_wrist_camera_installs_only_its_own_intrinsics_under_its_own_ledger_kind(take, tmp_path):
    calibration = tmp_path / "calibration"
    # A file placed by hand, which no install archived.
    calibration.mkdir()
    (calibration / RIGHT_WRIST_INTRINSICS).write_text('{"placed": "by hand"}')
    code, out, _ = _camera(
        take,
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        "Kim",
        role="wrist_right",
    )
    assert code == 0 and f"Installed: {RIGHT_WRIST_INTRINSICS} in {calibration}" in out
    assert [item["name"] for item in station_store.installed(calibration) if item["present"]] == [
        RIGHT_WRIST_INTRINSICS
    ]
    assert list(station_store.ledger(calibration)) == ["wrist_right_camera"]
    assert station_store.ledger(calibration)["wrist_right_camera"]["files"] == [RIGHT_WRIST_INTRINSICS]
    # The file the install replaced is kept beside the copy of the one installed.
    (kept,) = (calibration / station_store.HISTORY_DIR).glob(f"*/*_replaced_{RIGHT_WRIST_INTRINSICS}")
    assert kept.read_text() == '{"placed": "by hand"}'


@pytest.mark.parametrize("mode", ["both", "extrinsic"])
def test_a_wrist_role_with_a_mode_other_than_intrinsic_is_an_argument_error(take, tmp_path, mode):
    code, out, err = _camera(
        take, "--mode", mode, "--out", tmp_path / "review", "--calibration-dir", tmp_path / "c", role="wrist_left"
    )
    assert code == 2 and out == ""
    assert "--role wrist_left takes only --mode intrinsic" in err and err.startswith("usage:")
    assert list(tmp_path.iterdir()) == []


#: Names the station store's rule refuses: nothing, only white space, a character with no spelling, too long.
REFUSED_OPERATORS = ["", "  ", "\x01", "Kim\x00Lee", "k" * (station_store.MAX_OPERATOR_LENGTH + 1)]


@pytest.mark.parametrize("operator", [[], *(["--operator", name] for name in REFUSED_OPERATORS)])
def test_install_without_an_operator_name_the_station_store_accepts_is_an_argument_error(take, tmp_path, operator):
    code, _, err = _camera(
        take, "--out", tmp_path / "review", "--calibration-dir", tmp_path / "c", "--install", *operator
    )
    assert code == 2 and "--install needs --operator NAME: a name that is not blank, has no control" in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", REFUSED_OPERATORS)
def test_the_names_the_tool_refuses_are_the_ones_the_station_store_refuses(name):
    assert station_store.operator_name(name) is None


def test_a_board_that_cannot_exist_is_an_argument_error_in_the_librarys_words(take, tmp_path):
    code, _, err = _camera(take, "--marker-mm", "60", "--out", tmp_path / "review")
    assert code == 2 and "the board: the marker length must be more than 0 and less than the square length" in err


@pytest.mark.parametrize(
    "bad",
    [
        ["--squares", "8by6"],
        ["--squares", "8"],
        ["--scan-step", "0"],
        ["--picks", "many"],
        ["--camera-latency-ms", "nan"],
        ["--camera-latency-ms", "soon"],
        ["--latency-search-ms", "0"],
        ["--latency-search-ms", "-50"],
        ["--latency-search-ms", "inf"],
        ["--latency-search-ms", "wide"],
        ["--latency-search-ms", "1000.5"],
        ["--latency-search-ms", "1e9"],
        ["--role", "nose"],
        ["--model", "wide"],
    ],
)
def test_malformed_values_are_argument_errors(take, tmp_path, bad):
    code, _, err = _camera(take, "--out", tmp_path / "review", *bad)
    assert code == 2 and "error: argument" in err
    assert list(tmp_path.iterdir()) == []


def test_a_take_that_cannot_be_solved_exits_1_with_the_librarys_reason_and_no_traceback(take, tmp_path):
    # The default board is not the one in the take, so no frame shows it.
    code, out, err = _main(
        "camera", take, "--camera", CAMERA, "--role", "ego", "--scan-step", "4", "--out", tmp_path / "review"
    )
    assert code == 1 and out == ""
    assert err.splitlines()[-1] == (
        f"not solved: The board was not found in any frame of {CAMERA}. Check it is the 14x9 DICT_5X5_1000 "
        "board, and that it is in view, sharp and well lit."
    )
    assert "Traceback" not in err
    # The search is still left for review.
    assert (tmp_path / "review" / PICKS_FILE).is_file()


def test_a_directory_that_is_not_a_take_or_a_camera_it_does_not_hold_exits_1(take, tmp_path):
    (tmp_path / "empty").mkdir()
    code, _, err = _camera(tmp_path / "empty", "--out", tmp_path / "review")
    assert code == 1 and err == "not solved: the take could not be opened: it is not a recorded episode\n"
    code, _, err = _main("camera", take, "--camera", "side_camera", "--role", "ego", "--out", tmp_path / "review")
    assert code == 1 and err == "not solved: camera 'side_camera' is not in this take\n"
    assert not (tmp_path / "review").exists()


#: How the library's refusal of a review folder begins, whichever of its reasons follows.
REVIEW_FOLDER_REFUSED = "not solved: The review folder cannot be "


@pytest.mark.parametrize("where", ["episode/review", "episode", "review", "deeper/review", ".", ".."])
def test_a_review_folder_in_or_around_the_recorded_session_is_refused_before_anything_is_written(take, where):
    station = take.parent.parent
    before = _untouched(station)
    code, out, err = _camera(take, "--mode", "intrinsic", "--out", take.parent / where)
    # One line: the take was not scanned for a review folder that could not be written.
    assert code == 1 and out == "" and err.startswith(REVIEW_FOLDER_REFUSED) and err.count("\n") == 1
    assert _untouched(station) == before


def test_a_review_folder_that_links_into_the_recorded_session_is_refused_as_the_session_is(take, tmp_path):
    (tmp_path / "link").symlink_to(take.parent, target_is_directory=True)
    before = _untouched(take.parent)
    code, _, err = _camera(take, "--mode", "intrinsic", "--out", tmp_path / "link" / "review")
    assert code == 1 and err.startswith(REVIEW_FOLDER_REFUSED)
    assert _untouched(take.parent) == before


#: The tool's own refusals of a place in the recorded session, each the whole of what a refused run prints.
INSTALL_REFUSED = (
    "not solved: --install would write into the recorded session the take lies in, replacing the "
    "calibration files frozen with it; name the station's calibration directory with --calibration-dir\n"
)
DEFAULT_FOLDER_REFUSED = (
    "not solved: the review folder defaults to runs/ in the calibration directory, which here lies in the "
    "take's recorded session; name one outside the session with --out\n"
)
RESPELLED_FOLDER_REFUSED = (
    "not solved: the review folder named is the take's recorded session or lies in it; name one outside the "
    "session with --out\n"
)


@pytest.mark.parametrize("where", [".", "calibration"])
def test_the_default_review_folder_is_refused_with_the_way_out_when_the_calibration_directory_is_in_the_session(
    take, where
):
    before = _untouched(take.parent)
    # Without --out the run folder would go under the calibration directory, which here lies in the session.
    code, out, err = _camera(take, "--mode", "intrinsic", "--calibration-dir", take.parent / where)
    assert code == 1 and out == ""
    assert err == DEFAULT_FOLDER_REFUSED
    assert _untouched(take.parent) == before


def test_the_sessions_own_intrinsics_may_be_solved_against_with_a_review_folder_elsewhere(
    take, head_run, tmp_path
):
    episode = _own_take(take, tmp_path)
    # The recorder leaves the calibration files it froze with the take at the session's root.
    shutil.copy(head_run.calibration / HEAD_INTRINSICS, episode.parent / HEAD_INTRINSICS)
    before = _untouched(episode.parent)
    code, out, _ = _camera(
        episode, "--mode", "extrinsic", "--calibration-dir", episode.parent, "--out", tmp_path / "review"
    )
    assert code == 0 and "Extrinsics: excellent" in out
    assert (tmp_path / "review" / EXTRINSICS_FILE).is_file()
    assert _untouched(episode.parent) == before


@pytest.mark.parametrize("where", [".", "calibration", "episode"])
def test_an_install_into_the_recorded_session_is_refused_before_the_solve_and_nothing_is_written(
    take, head_run, tmp_path, where
):
    episode = _own_take(take, tmp_path)
    shutil.copy(head_run.calibration / HEAD_INTRINSICS, episode.parent / HEAD_INTRINSICS)
    before = _untouched(tmp_path)
    code, out, err = _camera(
        episode,
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        episode.parent / where,
        "--install",
        "--operator",
        "Kim",
    )
    assert code == 1 and out == ""
    # One line, and no progress before it: the take was not scanned for a result that could not be installed.
    assert err == INSTALL_REFUSED
    assert _untouched(tmp_path) == before


def test_an_install_into_a_calibration_directory_that_holds_the_session_leaves_the_session_alone(take, tmp_path):
    episode = _own_take(take, tmp_path)
    station = episode.parent.parent
    before = _untouched(episode.parent)
    code, out, _ = _camera(
        episode,
        "--mode",
        "intrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        station,
        "--install",
        "--operator",
        "Kim",
    )
    assert code == 0 and f"Installed: {HEAD_INTRINSICS} in {station}" in out
    assert (station / HEAD_INTRINSICS).is_file()
    assert _untouched(episode.parent) == before


def _written(install, review):
    """The arguments of a run that would install, or of one that names no review folder and so gets the default."""
    return ["--out", review, "--install", "--operator", "Kim"] if install else []


@pytest.fixture()
def linked(take, tmp_path):
    """A take of its own whose session holds a folder, with a link to the take, the session and the folder.

    The links stand in a directory away from the station: beside it, a link's own parent would hold the
    session, and a check that did not follow the link would still find the session there.
    """
    episode = _own_take(take, tmp_path)
    (episode.parent / "folder").mkdir()
    (tmp_path / "links").mkdir()
    for name, target in (("episode", episode), ("session", episode.parent), ("folder", episode.parent / "folder")):
        (tmp_path / "links" / name).symlink_to(target, target_is_directory=True)


@pytest.mark.usefixtures("linked")
@pytest.mark.parametrize(
    "take_named, directory_named",
    [
        ("links/episode", "station/session"),
        ("station/session/episode", "links/session"),
        ("station/session/episode", "links/folder"),
        ("links/episode", "links/folder"),
    ],
)
@pytest.mark.parametrize("install", [True, False])
def test_a_session_reached_through_a_link_is_refused_for_an_install_and_for_the_default_review_folder(
    tmp_path, take_named, directory_named, install
):
    before = _untouched(tmp_path)
    code, out, err = _camera(
        tmp_path / take_named,
        "--mode",
        "intrinsic",
        "--calibration-dir",
        tmp_path / directory_named,
        *_written(install, tmp_path / "review"),
    )
    assert code == 1 and out == ""
    assert err == (INSTALL_REFUSED if install else DEFAULT_FOLDER_REFUSED)
    assert _untouched(tmp_path) == before


@pytest.mark.parametrize("install", [True, False])
def test_a_session_named_by_a_relative_path_is_refused_for_an_install_and_for_the_default_review_folder(
    take, tmp_path, monkeypatch, install
):
    episode = _own_take(take, tmp_path)
    monkeypatch.chdir(episode.parent.parent)
    before = _untouched(tmp_path)
    code, out, err = _camera(
        Path("session") / "episode",
        "--mode",
        "intrinsic",
        "--calibration-dir",
        Path("session"),
        *_written(install, tmp_path / "review"),
    )
    assert code == 1 and out == ""
    assert err == (INSTALL_REFUSED if install else DEFAULT_FOLDER_REFUSED)
    assert _untouched(tmp_path) == before


def test_one_directory_is_one_place_however_it_is_reached_and_what_is_not_there_yet_goes_by_its_spelling(tmp_path):
    (tmp_path / "session").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "session", target_is_directory=True)
    # A link stands in here for any second name of a directory, such as one in another case where case is ignored.
    assert cli._same_directory(tmp_path / "link", tmp_path / "session")
    assert not cli._same_directory(tmp_path / "other", tmp_path / "session")
    assert cli._same_directory(tmp_path / "new", tmp_path / "new")
    assert not cli._same_directory(tmp_path / "new", tmp_path / "newer")
    assert not cli._same_directory(tmp_path / "new", tmp_path / "session")


def _ignores_case(directory):
    """Whether the volume finds a directory under its name written in the other case."""
    return directory.with_name(directory.name.swapcase()).exists()


@pytest.fixture(params=["on this volume", "on a volume that ignores case"])
def respelled_session(request, take, tmp_path, monkeypatch):
    """A take of its own, and its session named in another case where that names the same directory."""
    episode = _own_take(take, tmp_path)
    if request.param == "on a volume that ignores case":
        # Stands in for such a volume wherever the tests run: a refused run touches no file, so it never
        # meets the volume it really is on.
        monkeypatch.setattr(
            cli, "_same_directory", lambda one, other: str(one).casefold() == str(other).casefold()
        )
    elif not _ignores_case(episode.parent):
        pytest.skip("this volume tells names apart by case, so the other spelling names another directory")
    return SimpleNamespace(episode=episode, session=episode.parent.with_name("SESSION"))


@pytest.mark.parametrize("install", [True, False])
def test_a_session_named_in_another_spelling_is_refused_for_an_install_and_for_the_default_review_folder(
    respelled_session, tmp_path, install
):
    before = _untouched(tmp_path)
    code, out, err = _camera(
        respelled_session.episode,
        "--mode",
        "intrinsic",
        "--calibration-dir",
        respelled_session.session,
        *_written(install, tmp_path / "review"),
    )
    assert code == 1 and out == ""
    assert err == (INSTALL_REFUSED if install else DEFAULT_FOLDER_REFUSED)
    assert _untouched(tmp_path) == before


@pytest.mark.parametrize("where", [".", "review", "episode/review", "new/review"])
def test_a_review_folder_named_in_another_spelling_of_the_session_is_refused_before_anything_is_written(
    respelled_session, tmp_path, where
):
    before = _untouched(tmp_path)
    code, out, err = _camera(
        respelled_session.episode, "--mode", "intrinsic", "--out", respelled_session.session / where
    )
    assert code == 1 and out == ""
    assert err == RESPELLED_FOLDER_REFUSED
    assert _untouched(tmp_path) == before


def test_a_take_named_in_another_spelling_of_its_session_still_has_its_session_refused(
    respelled_session, tmp_path
):
    before = _untouched(tmp_path)
    code, out, err = _camera(
        respelled_session.session / "episode",
        "--mode",
        "intrinsic",
        "--calibration-dir",
        respelled_session.episode.parent,
        *_written(True, tmp_path / "review"),
    )
    assert code == 1 and out == "" and err == INSTALL_REFUSED
    assert _untouched(tmp_path) == before


@pytest.fixture()
def linked_into_session(take, tmp_path):
    """A take stored away from its recorded session, which holds a link to it and its frozen calibration."""
    storage = tmp_path / "storage" / "bulk"
    storage.mkdir(parents=True)
    shutil.copytree(take, storage / "episode")
    session = _recorded_session(tmp_path / "recordings" / "session")
    (session / "episode").symlink_to(storage / "episode", target_is_directory=True)
    (session / HEAD_INTRINSICS).write_text('{"frozen": "with the take"}')
    return session


@pytest.mark.parametrize("where", [".", "calibration"])
@pytest.mark.parametrize("install", [True, False])
def test_the_session_a_take_is_linked_into_is_kept_from_an_install_and_from_the_default_review_folder(
    linked_into_session, tmp_path, install, where
):
    before = _untouched(tmp_path)
    code, out, err = _camera(
        linked_into_session / "episode",
        "--mode",
        "intrinsic",
        "--calibration-dir",
        linked_into_session / where,
        *_written(install, tmp_path / "review"),
    )
    assert code == 1 and out == ""
    assert err == (INSTALL_REFUSED if install else DEFAULT_FOLDER_REFUSED)
    # The calibration frozen with the take, and everything else, is as it was.
    assert _untouched(tmp_path) == before


@pytest.mark.parametrize("where", [".", "review", "new/review"])
def test_a_review_folder_named_in_the_session_a_take_is_linked_into_is_refused_before_anything_is_written(
    linked_into_session, tmp_path, where
):
    before = _untouched(tmp_path)
    code, out, err = _camera(
        linked_into_session / "episode", "--mode", "intrinsic", "--out", linked_into_session / where
    )
    # The library looks only at where the take is stored, so this session is the tool's own to keep.
    assert code == 1 and out == "" and err == RESPELLED_FOLDER_REFUSED
    assert _untouched(tmp_path) == before


def test_the_directory_a_linked_take_is_stored_in_is_kept_as_its_session_too(linked_into_session, tmp_path):
    before = _untouched(tmp_path)
    code, out, err = _camera(
        linked_into_session / "episode",
        "--mode",
        "intrinsic",
        "--calibration-dir",
        tmp_path / "storage" / "bulk",
        *_written(True, tmp_path / "review"),
    )
    assert code == 1 and out == "" and err == INSTALL_REFUSED
    assert _untouched(tmp_path) == before


def test_a_take_linked_into_its_session_is_solved_with_a_review_folder_and_an_install_elsewhere(
    linked_into_session, tmp_path
):
    before = _untouched(linked_into_session)
    code, out, _ = _camera(
        linked_into_session / "episode",
        "--mode",
        "intrinsic",
        "--calibration-dir",
        tmp_path / "calibration",
        *_written(True, tmp_path / "review"),
    )
    assert code == 0 and f"Installed: {HEAD_INTRINSICS} in {tmp_path / 'calibration'}" in out
    assert _untouched(linked_into_session) == before


def test_a_review_folder_that_holds_an_earlier_runs_files_is_refused_and_left_as_it_was(take, head_run):
    before = _untouched(head_run.review)
    # A run that solves less than the first would leave the first's extrinsics beside its own summary.
    code, out, err = _camera(take, "--mode", "intrinsic", "--out", head_run.review)
    # One line, in the library's words: the folder is named, and the take was not scanned.
    assert code == 1 and out == ""
    assert err.startswith("not solved: The review folder review ") and err.count("\n") == 1
    assert _untouched(head_run.review) == before


def test_a_review_folder_name_that_a_file_already_stands_at_is_refused_and_the_file_left(take, tmp_path):
    (tmp_path / "review").write_text("in the way")
    code, out, err = _camera(take, "--mode", "intrinsic", "--out", tmp_path / "review")
    assert code == 1 and out == "" and err.startswith("not solved: ") and "Traceback" not in err
    assert [path.name for path in tmp_path.iterdir()] == ["review"]
    assert (tmp_path / "review").read_text() == "in the way"


def test_a_review_folder_that_exists_and_is_empty_is_written_into(take, tmp_path):
    (tmp_path / "review").mkdir()
    code, out, _ = _camera(take, "--mode", "intrinsic", "--out", tmp_path / "review")
    assert code == 0 and f"Review files: {tmp_path / 'review'}" in out
    assert (tmp_path / "review" / INTRINSICS_FILE).is_file()


def test_the_review_folder_defaults_to_a_dated_run_folder_in_the_stations_calibration_directory(
    take, tmp_path, monkeypatch
):
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    code, out, _ = _camera(take, "--mode", "intrinsic")
    assert code == 0
    (run,) = (tmp_path / "calibration" / "runs").iterdir()
    assert re.fullmatch(r"\d{8}-\d{6}_camera_ego", run.name) and (run / INTRINSICS_FILE).is_file()
    assert f"Review files: {run}" in out
    # Reviewing is not installing: the run folder is all the calibration directory gained.
    assert [path.name for path in (tmp_path / "calibration").iterdir()] == ["runs"]


def test_the_default_review_folder_is_the_one_the_station_store_names_for_the_camera_tool_and_the_role(
    take, tmp_path, monkeypatch
):
    asked = []

    def run_directory(directory, tool, role, now=None):
        asked.append((directory, tool, role))
        return tmp_path / "named by the store"

    # The page's solves ask the same function, so a station's review folders are one series.
    monkeypatch.setattr(station_store, "run_directory", run_directory)
    code, out, _ = _camera(take, "--mode", "intrinsic", "--calibration-dir", tmp_path / "c", role="wrist_left")
    assert code == 0 and asked == [(tmp_path / "c", station_store.CAMERA_RUN_TOOL, "wrist_left")]
    assert f"Review files: {tmp_path / 'named by the store'}" in out
    assert (tmp_path / "named by the store" / INTRINSICS_FILE).is_file()


def test_extrinsic_mode_without_installed_intrinsics_exits_1_and_says_to_calibrate_them_first(take, tmp_path):
    code, out, err = _camera(
        take, "--mode", "extrinsic", "--out", tmp_path / "review", "--calibration-dir", tmp_path / "calibration"
    )
    assert code == 1 and out == ""
    assert err == (
        "not solved: Solving only the extrinsics needs the camera's installed intrinsics, and there are none. "
        "Calibrate the intrinsics first.\n"
    )
    assert list(tmp_path.iterdir()) == []


def test_extrinsic_mode_refuses_installed_intrinsics_it_cannot_read_naming_the_file(take, tmp_path):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / HEAD_INTRINSICS).write_text("{")
    code, _, err = _camera(
        take, "--mode", "extrinsic", "--out", tmp_path / "review", "--calibration-dir", calibration
    )
    assert code == 1 and err == f"not solved: {HEAD_INTRINSICS} is not valid JSON\n"
    assert not (tmp_path / "review").exists()


def test_extrinsic_mode_solves_against_the_installed_intrinsics_and_installs_only_the_extrinsics(
    take, head_run, tmp_path
):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    shutil.copy(head_run.calibration / HEAD_INTRINSICS, calibration / HEAD_INTRINSICS)
    installed = (calibration / HEAD_INTRINSICS).read_bytes()
    code, out, _ = _camera(
        take,
        "--mode",
        "extrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        "Kim",
    )
    assert code == 0
    assert "Extrinsics: excellent" in out and "Intrinsics:" not in out
    # Solved against what is installed, so there are no intrinsics of this run to go in with it.
    assert "  may be installed\n" in out and "this run's intrinsics" not in out
    assert f"Installed: {HEAD_EXTRINSICS} in {calibration}\n" in out and HEAD_INTRINSICS not in out
    assert (calibration / HEAD_INTRINSICS).read_bytes() == installed
    assert station_store.ledger(calibration)["headset"]["files"] == [HEAD_EXTRINSICS]
    assert not (tmp_path / "review" / INTRINSICS_FILE).exists()


#: The synthetic take's pictures are those of an ideal pinhole camera, which is what corrected video is of.
CORRECTED = {
    "rectified": True,
    "model": "pinhole",
    "dist_coeffs": [0.0] * 5,
    "image_size_wh": list(synthetic.SIZE),
    "K": synthetic.K_TRUE.tolist(),
}
CORRECTED_VIDEO = (
    "Corrected video: this take was recorded already corrected, so the position is solved against the corrected "
    f"picture's camera and not the installed {HEAD_INTRINSICS}"
)


def _recorded_corrected(take, tmp_path, where="session", record=None):
    """A copy of the take whose record says what was done to its video; unless told otherwise, that the head
    camera's was recorded corrected."""
    episode = _own_take(take, tmp_path)
    # The capture stack leaves this record in a session whose video it corrected; an offline copy in its episode.
    holder = episode.parent if where == "session" else episode
    record = {"version": 1, "cameras": {CAMERA: CORRECTED}} if record is None else record
    (holder / RECORD_NAME).write_text(record if isinstance(record, str) else json.dumps(record))
    return episode


def _stopped_at_the_solve(monkeypatch):
    """Have the tool stop where the solve would start; returns what the solve was asked for by then."""
    asked = {}

    def stop(episode, camera, **options):
        asked.update(options)
        raise cli.CalibrationError("stopped at the solve")

    monkeypatch.setattr(cli, "run_camera_calibration", stop)
    return asked


@pytest.mark.parametrize("where", ["session", "episode"])
@pytest.mark.parametrize("mode", ["both", "intrinsic"])
def test_a_lens_solve_of_a_take_recorded_corrected_is_refused_in_the_pages_sentence_before_any_work(
    take, tmp_path, mode, where
):
    episode = _recorded_corrected(take, tmp_path, where)
    before = _untouched(tmp_path)
    code, out, err = _camera(
        episode, "--mode", mode, "--out", tmp_path / "review", "--calibration-dir", tmp_path / "calibration"
    )
    # The sentence alone: no frame was scanned, and nothing was made.
    assert code == 1 and out == "" and err == f"not solved: {TAKE_RECORDED_CORRECTED}\n"
    assert _untouched(tmp_path) == before


def test_a_wrist_cameras_lens_is_not_solved_from_a_take_recorded_corrected_either(take, tmp_path):
    episode = _recorded_corrected(take, tmp_path)
    code, out, err = _camera(episode, "--out", tmp_path / "review", role="wrist_left")
    assert code == 1 and out == "" and err == f"not solved: {TAKE_RECORDED_CORRECTED}\n"


def test_a_position_only_run_on_a_take_recorded_corrected_solves_against_the_corrected_camera_and_says_so(
    take, tmp_path
):
    episode = _recorded_corrected(take, tmp_path)
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    # The installed file describes the lens, which corrected video no longer shows. It takes no part: here it
    # could not even be read.
    (calibration / HEAD_INTRINSICS).write_text("{")
    code, out, err = _camera(
        episode, "--mode", "extrinsic", "--out", tmp_path / "review", "--calibration-dir", calibration
    )
    assert code == 0, err
    assert out.splitlines()[:2] == [f"Camera {CAMERA}, role ego, mode extrinsic", CORRECTED_VIDEO]
    assert "Extrinsics: excellent" in out and "Intrinsics:" not in out
    extrinsics = json.loads((tmp_path / "review" / EXTRINSICS_FILE).read_text())
    forward, left, up = (1000.0 * extrinsics["T_headset_camera"][axis][3] for axis in range(3))
    # Where the synthetic camera really sits, which a solve through any other camera would miss.
    assert abs(forward - 80) < 3 and abs(left - 20) < 3 and abs(up + 30) < 3


def test_the_camera_a_position_only_run_is_given_is_the_one_the_take_saw(take, head_run, tmp_path, monkeypatch):
    asked = _stopped_at_the_solve(monkeypatch)
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    shutil.copy(head_run.calibration / HEAD_INTRINSICS, calibration / HEAD_INTRINSICS)
    installed = load_intrinsics(calibration / HEAD_INTRINSICS)
    arguments = ("--mode", "extrinsic", "--out", tmp_path / "review", "--calibration-dir", calibration)

    # Recorded corrected: the ideal pinhole camera the take's own record describes.
    corrected = _recorded_corrected(take, tmp_path / "corrected")
    assert _camera(corrected, *arguments)[2] == "not solved: stopped at the solve\n"
    seen = asked["installed_intrinsics"]
    assert seen.K.tolist() == CORRECTED["K"] and not seen.dist.any() and seen.model == "pinhole"

    # Recorded as received, or listed as left alone by an offline copy: the installed lens calibration.
    left_alone = {"cameras": {CAMERA: {"rectified": False, "reason": "no camera role was given for this video"}}}
    for episode in (take, _recorded_corrected(take, tmp_path / "left_alone", "episode", left_alone)):
        assert _camera(episode, *arguments)[2] == "not solved: stopped at the solve\n"
        seen = asked["installed_intrinsics"]
        assert seen.K.tolist() == installed.K.tolist() and seen.dist.tolist() == installed.dist.tolist()

    # A lens solve of such a take goes ahead, and is given no camera: it solves its own.
    assert _camera(take, "--mode", "both", "--out", tmp_path / "review")[2] == "not solved: stopped at the solve\n"
    assert asked["installed_intrinsics"] is None


@pytest.mark.parametrize(
    ("record", "said"),
    [
        ("{not json", RECORD_UNREADABLE),
        ('{"version": 1}', RECORD_UNREADABLE),
        (
            {"cameras": {CAMERA: {"rectified": True}}},
            "this take's video was recorded corrected, and rectification.json: K must be a finite 3x3 matrix",
        ),
    ],
)
def test_a_take_whose_record_cannot_tell_what_its_video_is_of_is_not_solved_against_a_guess(
    take, tmp_path, record, said
):
    episode = _recorded_corrected(take, tmp_path, record=record)
    code, out, err = _camera(
        episode, "--mode", "extrinsic", "--out", tmp_path / "review", "--calibration-dir", tmp_path / "calibration"
    )
    assert code == 1 and out == "" and err == f"not solved: {said}\n"
    assert not (tmp_path / "review").exists() and not (tmp_path / "calibration").exists()


def test_a_lens_solve_of_a_take_whose_record_cannot_be_read_is_refused_as_unknown(take, tmp_path):
    episode = _recorded_corrected(take, tmp_path, record="{not json")
    code, out, err = _camera(episode, "--out", tmp_path / "review", "--calibration-dir", tmp_path / "calibration")
    assert code == 1 and out == "" and err == f"not solved: {RECORD_UNREADABLE}\n"


#: What the tool says of a take that cannot say how its video was recorded, after "not solved: " or the like.
VIDEO_UNKNOWN = (
    "this take is not in the session it was recorded in, so whether its video was recorded corrected is unknown; "
    "pass --video-as-received if it was recorded without rectification"
)


@pytest.fixture()
def carried_off(take, tmp_path):
    """The take copied to another place without its session, where the record of a corrected run would be."""
    copy = tmp_path / "laptop" / "episode"
    shutil.copytree(take, copy)
    return copy


@pytest.mark.parametrize("mode", ["both", "intrinsic", "extrinsic"])
def test_a_take_outside_its_recorded_session_is_not_solved_because_nothing_says_how_its_video_was_recorded(
    carried_off, calibrated, tmp_path, mode
):
    assert VIDEO_UNKNOWN.startswith(TAKE_OUTSIDE_SESSION) and not lies_in_recorded_session(carried_off)
    before = _untouched(tmp_path)
    code, out, err = _camera(
        carried_off, "--mode", mode, "--out", tmp_path / "review", "--calibration-dir", calibrated
    )
    # One sentence, before any frame is scanned: solved from corrected video the result would only look right.
    assert code == 1 and out == "" and err == f"not solved: {VIDEO_UNKNOWN}\n"
    assert _untouched(tmp_path) == before


def test_rectify_refuses_a_take_outside_its_recorded_session_in_the_same_sentence(
    carried_off, calibrated, tmp_path
):
    before = _untouched(tmp_path)
    code, out, err = _rectify(carried_off, calibrated, "--out", tmp_path / "out" / "episode")
    assert code == 1 and out == "" and err == f"not rectified: {VIDEO_UNKNOWN}\n"
    assert _untouched(tmp_path) == before


def test_a_take_named_by_where_the_link_in_its_session_leads_has_left_its_session_too(
    linked_into_session, tmp_path, monkeypatch
):
    _stopped_at_the_solve(monkeypatch)
    stored = tmp_path / "storage" / "bulk" / "episode"
    arguments = ("--mode", "intrinsic", "--out", tmp_path / "review", "--calibration-dir", tmp_path / "c")
    assert _camera(stored, *arguments)[2] == f"not solved: {VIDEO_UNKNOWN}\n"
    # Named through its session, the same take can say, and goes on to the solve.
    assert _camera(linked_into_session / "episode", *arguments)[2] == "not solved: stopped at the solve\n"


def test_a_take_outside_its_session_is_worked_on_when_the_operator_states_its_video_was_recorded_as_received(
    carried_off, calibrated, tmp_path
):
    code, out, _ = _camera(carried_off, "--mode", "intrinsic", "--out", tmp_path / "review", "--video-as-received")
    assert code == 0 and "Intrinsics: excellent" in out
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify(carried_off, calibrated, "--out", out_dir, "--video-as-received")
    assert code == 0 and _files(out_dir) == [f"{CAMERA}.mp4", RECORD_NAME]


def test_a_position_only_run_on_a_take_stated_to_be_as_received_is_solved_through_the_installed_lens(
    carried_off, head_run, tmp_path, monkeypatch
):
    asked = _stopped_at_the_solve(monkeypatch)
    installed = load_intrinsics(head_run.calibration / HEAD_INTRINSICS)
    code, _, err = _camera(
        carried_off,
        "--mode",
        "extrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        head_run.calibration,
        "--video-as-received",
    )
    assert code == 1 and err == "not solved: stopped at the solve\n"
    assert asked["installed_intrinsics"].K.tolist() == installed.K.tolist()


@pytest.mark.parametrize("corrected", [True, False])
def test_a_take_outside_its_session_that_carries_a_record_of_its_own_is_read_by_that_record(
    carried_off, calibrated, tmp_path, monkeypatch, corrected
):
    _stopped_at_the_solve(monkeypatch)
    entry = CORRECTED if corrected else {"rectified": False, "reason": "no camera role was given for this video"}
    (carried_off / RECORD_NAME).write_text(json.dumps({"version": 1, "cameras": {CAMERA: entry}}))
    code, _, err = _camera(carried_off, "--mode", "intrinsic", "--out", tmp_path / "review")
    # The record travels with the take and speaks for it: no flag is asked for.
    assert code == 1
    assert err == f"not solved: {TAKE_RECORDED_CORRECTED if corrected else 'stopped at the solve'}\n"


def test_what_the_operator_states_does_not_stand_against_a_record_that_says_the_video_was_corrected(
    take, calibrated, tmp_path
):
    episode = _recorded_corrected(take, tmp_path)
    code, out, err = _camera(episode, "--mode", "intrinsic", "--out", tmp_path / "review", "--video-as-received")
    assert code == 1 and out == "" and err == f"not solved: {TAKE_RECORDED_CORRECTED}\n"
    code, out, err = _rectify(episode, calibrated, "--out", tmp_path / "out" / "episode", "--video-as-received")
    assert code == 1 and err == (
        f"not rectified: no camera video could be rectified ({CAMERA}: this video was recorded already "
        "corrected)\n"
    )


def test_what_is_no_take_at_all_is_refused_as_that_wherever_it_lies(tmp_path):
    (tmp_path / "empty").mkdir()
    # Not "this take is not in its session": there is no take to say it of.
    code, _, err = _camera(tmp_path / "empty", "--out", tmp_path / "review")
    assert code == 1 and err == "not solved: the take could not be opened: it is not a recorded episode\n"
    code, _, err = _main("rectify", tmp_path / "nowhere", "--camera", f"ego={CAMERA}")
    assert code == 1 and err == "not rectified: nowhere is not a recorded episode\n"


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser reads a directory whatever its permissions say")
def test_installed_intrinsics_that_may_not_be_read_are_said_to_be_that_and_not_to_be_missing(take, tmp_path):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / HEAD_INTRINSICS).write_text(json.dumps(rectify_helpers.good_record()))
    calibration.chmod(0)
    try:
        code, out, err = _camera(
            take, "--mode", "extrinsic", "--out", tmp_path / "review", "--calibration-dir", calibration
        )
    finally:
        calibration.chmod(0o700)
    # Told to calibrate the intrinsics first, the operator would replace a calibration that is there.
    assert code == 1 and out == "" and err == f"not solved: {HEAD_INTRINSICS} could not be read\n"


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser reads a directory whatever its permissions say")
def test_rectify_says_a_station_or_an_episode_that_may_not_be_read_could_not_be_read_and_prints_no_traceback(
    take, tmp_path
):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / HEAD_INTRINSICS).write_text(json.dumps(rectify_helpers.good_record()))
    episode = _own_take(take, tmp_path)
    calibration.chmod(0)
    try:
        code, out, err = _rectify(episode, calibration, "--out", tmp_path / "out" / "episode")
    finally:
        calibration.chmod(0o700)
    assert code == 1 and out == "" and "Traceback" not in err
    assert err == (
        f"not rectified: no camera video could be rectified ({CAMERA}: {HEAD_INTRINSICS} could not be read)\n"
    )
    # An episode that may be entered and not listed, and one that may be listed and not entered.
    for mode, said in (
        (0o100, "not rectified: episode could not be read\n"),
        (0o400, f"not rectified: no camera video could be rectified ({CAMERA}: {RECORD_UNREADABLE})\n"),
    ):
        episode.chmod(mode)
        try:
            code, out, err = _rectify(episode, calibration, "--out", tmp_path / "out" / "episode")
        finally:
            episode.chmod(0o700)
        assert code == 1 and out == "" and err == said


def test_extrinsics_graded_bad_are_explained_and_left_uninstalled_while_the_intrinsics_are_installed(
    take, tmp_path
):
    calibration = tmp_path / "calibration"
    # A latency the camera does not have sets each frame against a head pose from another moment.
    code, out, _ = _camera(
        take,
        "--camera-latency-ms",
        "20",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        "Kim",
    )
    assert code == 0
    assert "Intrinsics: excellent" in out and "Extrinsics: bad" in out and "Overall: bad" in out
    # A lag given as a number is used as it stands and nothing is searched.
    assert "  camera lag 20 ms, as given\n" in out
    reason = re.search(
        r"  not installable: (Extrinsics graded bad are not installed: the board wanders .+ mm\.)", out
    )
    assert reason and "  - The board wanders " in out
    assert f"Installed: {HEAD_INTRINSICS}" in out
    assert f"Not installed: {HEAD_EXTRINSICS}: {reason.group(1)}" in out
    assert [item["name"] for item in station_store.installed(calibration) if item["present"]] == [HEAD_INTRINSICS]
    assert station_store.ledger(calibration)["headset"]["files"] == [HEAD_INTRINSICS]


def test_a_run_of_both_parts_keeps_and_installs_its_intrinsics_when_the_position_cannot_be_solved(take, tmp_path):
    calibration = tmp_path / "calibration"
    code, out, _ = _camera(
        take,
        "--camera-latency-ms",
        "100",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        "Kim",
    )
    assert code == 0
    assert "Intrinsics: excellent" in out and "Overall: excellent" in out
    assert "Extrinsics: not solved: The board seemed to move: only " in out
    assert f"Installed: {HEAD_INTRINSICS}" in out
    assert f"Not installed: {HEAD_EXTRINSICS}: it was not solved" in out
    assert [item["name"] for item in station_store.installed(calibration) if item["present"]] == [HEAD_INTRINSICS]


def _solve_whole(take, tmp_path, *argv):
    # Every frame is looked at: the takes recorded with a lag are short.
    return _main(
        "camera",
        take,
        "--camera",
        CAMERA,
        "--role",
        "ego",
        *BOARD,
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        tmp_path / "calibration",
        *argv,
    )


def test_auto_finds_the_camera_lag_of_a_take_that_cannot_be_solved_as_recorded(lagged_take, tmp_path):
    code, out, _ = _solve_whole(lagged_take, tmp_path)
    assert code == 0 and "Extrinsics: excellent" in out and "Overall: excellent" in out
    assert re.search(
        r"  camera lag 50 ms, found from the take "
        r"\(the board stands within \d+\.\d mm with it; the take cannot be solved without it\)\n",
        out,
    )
    record = json.loads((tmp_path / "review" / EXTRINSICS_FILE).read_text())
    assert record["camera_latency_s"] == 0.05 and record["camera_latency_search"]["adopted"] is True
    forward, left, up = (1000.0 * record["T_headset_camera"][axis][3] for axis in range(3))
    assert abs(forward - 80) < 3 and abs(left - 20) < 3 and abs(up + 30) < 3


def test_auto_finds_the_camera_lag_of_a_take_that_solves_badly_as_recorded(slightly_lagged_take, tmp_path):
    code, out, _ = _solve_whole(slightly_lagged_take, tmp_path)
    assert code == 0 and "Extrinsics: excellent" in out
    found = re.search(
        r"  camera lag [123]0 ms, found from the take "
        r"\(the board stands within (\d+\.\d) mm with it, (\d+\.\d) mm without\)\n",
        out,
    )
    # The lag is found to within one step of the search.
    assert found and float(found.group(2)) > 10 * float(found.group(1))


@pytest.mark.parametrize(
    "given, solved",
    [
        (["--camera-latency-ms", "50"], "  camera lag 50 ms, as given\n"),
        (["--camera-latency-ms", "0"], None),
        # The search is told to stop short of the lag the take has.
        (["--latency-search-ms", "20"], None),
    ],
)
def test_a_lag_given_as_a_number_is_used_without_a_search_and_a_search_reaches_only_as_far_as_it_is_told(
    lagged_take, tmp_path, given, solved
):
    code, out, _ = _solve_whole(lagged_take, tmp_path, *given)
    assert code == 0 and "Intrinsics: excellent" in out
    if solved is None:
        assert "Extrinsics: not solved: The board seemed to move" in out and "camera lag" not in out
    else:
        assert "Extrinsics: excellent" in out and solved in out


def test_a_search_range_past_the_furthest_a_lag_is_looked_for_is_an_argument_error_in_words(take, tmp_path):
    # Every step of the range is one more solve, so a slip of the hand would ask for a search that does not end.
    code, out, err = _camera(take, "--latency-search-ms", "1e9", "--out", tmp_path / "review")
    assert code == 2 and out == ""
    assert (
        "argument --latency-search-ms: '1e9' is more than 1000, the furthest a camera's lag is looked for" in err
    )
    assert list(tmp_path.iterdir()) == []


def test_the_furthest_search_range_is_still_accepted(head_run, take, tmp_path, monkeypatch):
    given = {}

    def solve(*args, **options):
        given.update(options)
        return _graded_again(head_run, "both", {}, with_extrinsics=True)

    monkeypatch.setattr(cli, "run_camera_calibration", solve)
    assert _camera(take, "--latency-search-ms", "1000", "--out", tmp_path / "review")[0] == 0
    assert given["latency_search_s"] == 1.0


def test_a_search_range_beside_a_lag_given_as_a_number_is_an_argument_error(take, tmp_path):
    code, out, err = _camera(
        take, "--camera-latency-ms", "20", "--latency-search-ms", "50", "--out", tmp_path / "review"
    )
    assert code == 2 and out == ""
    assert "--latency-search-ms applies only with --camera-latency-ms auto" in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "asked, lag_s, search_s",
    [
        # Left to the take, the lag is looked for as far either way as the library's default, the page's too.
        ([], 0.0, "the library's default"),
        (["--camera-latency-ms", "auto"], 0.0, "the library's default"),
        (["--latency-search-ms", "50"], 0.0, 0.05),
        (["--camera-latency-ms", "35"], 0.035, None),
    ],
)
def test_the_lag_search_reaches_as_far_as_the_librarys_default_unless_a_range_or_a_lag_is_given(
    head_run, take, tmp_path, monkeypatch, asked, lag_s, search_s
):
    given = {}

    def solve(*args, **options):
        given.update(options)
        return _graded_again(head_run, "both", {}, with_extrinsics=True)

    monkeypatch.setattr(cli, "run_camera_calibration", solve)
    # The tool's default is the library's own name, given here a range no code would state by itself, so a
    # copy of today's number in the tool would show.
    assert cli.DEFAULT_LAG_SEARCH_S is DEFAULT_LAG_SEARCH_S
    monkeypatch.setattr(cli, "DEFAULT_LAG_SEARCH_S", 0.37)
    assert _camera(take, "--out", tmp_path / "review", *asked)[0] == 0
    expected = 0.37 if search_s == "the library's default" else search_s
    assert (given["camera_latency_s"], given["latency_search_s"]) == (lag_s, expected)


def test_auto_is_accepted_in_any_case_and_a_run_that_solves_no_position_ignores_the_lag(take, tmp_path):
    code, out, _ = _camera(
        take,
        "--mode",
        "intrinsic",
        "--camera-latency-ms",
        "AUTO",
        "--latency-search-ms",
        "50",
        "--out",
        tmp_path / "review",
    )
    assert code == 0 and "Intrinsics: excellent" in out and "camera lag" not in out


def _graded_again(head_run, mode, intrinsics_changes, with_extrinsics):
    # The synthetic take always solves well, so its records are graded again with a number made worse.
    intrinsics = json.loads((head_run.review / INTRINSICS_FILE).read_text()) | intrinsics_changes
    extrinsics = json.loads((head_run.review / EXTRINSICS_FILE).read_text()) if with_extrinsics else None
    picks = json.loads((head_run.review / PICKS_FILE).read_text())
    return CameraCalibrationResult(
        CAMERA, mode, intrinsics, extrinsics, grade_calibration(intrinsics, extrinsics), picks, []
    )


def test_a_position_solved_with_intrinsics_too_poor_to_install_is_not_installed_either(
    head_run, take, tmp_path, monkeypatch
):
    result = _graded_again(head_run, "both", {"rms_calibrate_camera": 0.7}, with_extrinsics=True)
    monkeypatch.setattr(cli, "run_camera_calibration", lambda *args, **options: result)
    calibration = tmp_path / "calibration"
    code, out, _ = _camera(
        take, "--out", tmp_path / "review", "--calibration-dir", calibration, "--install", "--operator", "Kim"
    )
    assert code == 0
    assert "Intrinsics: acceptable" in out and "Extrinsics: excellent" in out and "Overall: acceptable" in out
    unfit = (
        "The camera's position was solved with this run's intrinsics, which are not good enough to install, "
        "and it would not fit the intrinsics the station has."
    )
    poor = "Intrinsics are installed only when excellent, and this solve is acceptable at 0.70 px."
    assert f"  not installable: {poor}\n" in out and f"  not installable: {unfit}\n" in out
    assert f"Not installed: {HEAD_INTRINSICS}: {poor}\n" in out
    assert f"Not installed: {HEAD_EXTRINSICS}: {unfit}\n" in out
    assert "Installed:" not in out and not calibration.exists()


def test_intrinsics_whose_lens_model_stops_short_of_the_pictures_corners_say_so_in_the_summary_and_the_advice(
    head_run, take, tmp_path, monkeypatch
):
    result = _graded_again(head_run, "intrinsic", {"picture_corner_angle_deg": None}, with_extrinsics=False)
    monkeypatch.setattr(cli, "run_camera_calibration", lambda *args, **options: result)
    code, out, _ = _camera(take, "--mode", "intrinsic", "--out", tmp_path / "review")
    assert code == 0
    assert re.search(
        r"\n  Corners seen out to \d+ degrees from the axis; the lens model does not reach the picture's "
        r"corners\.\n",
        out,
    )
    assert "  - The lens model does not reach the picture's corners: " in out
    assert "not assessed" not in out


@pytest.fixture(scope="module")
def fisheye_take(tmp_path_factory):
    """A take through a fisheye head camera, its board carried round the lens's wide field."""
    path = _recorded_session(tmp_path_factory.mktemp("fisheye") / "session") / "episode"
    synthetic.write_episode(path, frames=60, fisheye=True)
    return path


@pytest.fixture(scope="module")
def fisheye_run(fisheye_take, tmp_path_factory):
    """One solve of the fisheye take under the fisheye model, with install."""
    root = tmp_path_factory.mktemp("fisheye_run")
    code, out, _ = _main(
        "camera",
        fisheye_take,
        "--camera",
        CAMERA,
        "--role",
        "ego",
        *BOARD,
        "--model",
        "fisheye",
        "--out",
        root / "review",
        "--calibration-dir",
        root / "calibration",
        "--install",
        "--operator",
        "Kim",
    )
    return SimpleNamespace(code=code, out=out, review=root / "review", calibration=root / "calibration")


def test_a_fisheye_camera_is_solved_under_the_fisheye_model_when_asked_and_installed_as_one(fisheye_run):
    assert fisheye_run.code == 0
    out = fisheye_run.out
    intrinsics = json.loads((fisheye_run.review / INTRINSICS_FILE).read_text())
    assert intrinsics["model"] == "fisheye" and len(intrinsics["dist_coeffs"]) == 4
    assert "Intrinsics: excellent" in out and "Extrinsics: excellent" in out and "Overall: excellent" in out
    # Four coefficients of the fisheye model, which the line says: five of the other model would read alike.
    assert "  fisheye model, distortion " + " ".join(f"{value:+.5f}" for value in intrinsics["dist_coeffs"]) in out
    assert f"  {_field_of_view(intrinsics)}\n" in out
    # The board was carried far enough out for the wide lens: the picture's corners lie past 70 degrees.
    assert intrinsics["picture_corner_angle_deg"] > 70
    assert f"Installed: {HEAD_INTRINSICS} in {fisheye_run.calibration}\n" in out
    installed = load_intrinsics(fisheye_run.calibration / HEAD_INTRINSICS)
    assert installed.model == "fisheye" and installed.dist.size == 4
    assert np.allclose(installed.K, synthetic.FISHEYE_K, atol=1.5)


def test_the_lens_model_is_the_pinhole_one_unless_another_is_asked_for(fisheye_take, tmp_path):
    code, out, _ = _main(
        "camera",
        fisheye_take,
        "--camera",
        CAMERA,
        "--role",
        "ego",
        "--mode",
        "intrinsic",
        *BOARD,
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        tmp_path / "calibration",
    )
    assert code == 0
    intrinsics = json.loads((tmp_path / "review" / INTRINSICS_FILE).read_text())
    assert intrinsics["model"] == "pinhole" and len(intrinsics["dist_coeffs"]) == 5
    assert "  pinhole model, distortion " in out and "  fisheye model, distortion " not in out
    # The wrong model for this lens: whatever the grade makes of the fit, the summary's is the grade's.
    assert f"Intrinsics: {grade_calibration(intrinsics, None)['intrinsics']['grade']}\n" in out


def test_a_position_only_run_solves_through_installed_fisheye_intrinsics_under_their_own_model(
    fisheye_take, fisheye_run, tmp_path
):
    code, out, _ = _main(
        "camera",
        fisheye_take,
        "--camera",
        CAMERA,
        "--role",
        "ego",
        "--mode",
        "extrinsic",
        *BOARD,
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        fisheye_run.calibration,
    )
    assert code == 0 and "Extrinsics: excellent" in out and "Intrinsics:" not in out
    record = json.loads((tmp_path / "review" / EXTRINSICS_FILE).read_text())
    forward, left, up = (1000.0 * record["T_headset_camera"][axis][3] for axis in range(3))
    assert abs(forward - 80) < 3 and abs(left - 20) < 3 and abs(up + 30) < 3


@pytest.mark.parametrize("model", ["pinhole", "fisheye"])
def test_a_lens_model_named_beside_a_position_only_run_is_an_argument_error(take, tmp_path, model):
    code, out, err = _camera(take, "--mode", "extrinsic", "--model", model, "--out", tmp_path / "review")
    assert code == 2 and out == ""
    assert "--model applies only when the intrinsics are solved" in err and err.startswith("usage:")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("asked, solved_under", [([], "pinhole"), (["--model", "fisheye"], "fisheye")])
def test_the_lens_model_asked_for_is_the_one_the_solve_is_run_under(
    head_run, take, tmp_path, monkeypatch, asked, solved_under
):
    given = {}

    def solve(*args, **options):
        given.update(options)
        return _graded_again(head_run, "both", {}, with_extrinsics=True)

    monkeypatch.setattr(cli, "run_camera_calibration", solve)
    assert _camera(take, "--out", tmp_path / "review", *asked)[0] == 0
    assert given["model"] == solved_under


def test_a_review_folder_that_cannot_be_written_exits_1_without_a_traceback(take, tmp_path):
    (tmp_path / "file").write_text("in the way")
    code, out, err = _camera(take, "--mode", "intrinsic", "--out", tmp_path / "file" / "review")
    assert code == 1 and out == ""
    assert "not solved: the review folder could not be written: " in err.splitlines()[-1]
    assert "Traceback" not in err


def _head_pose_chunks(episode):
    array = episode / "pico_controller" / "head_pose"
    return [path for path in array.rglob("*") if path.is_file() and path.name != "zarr.json"]


def _without_head_pose_chunks(episode):
    # What an interrupted copy of a take leaves: the array's description without its rows, which read as zeros.
    for chunk in _head_pose_chunks(episode):
        chunk.unlink()


def _metadata_replaced(member, text):
    return lambda episode: (episode / member / "zarr.json").write_text(text)


DAMAGE = {
    "a group whose metadata is not JSON": _metadata_replaced("pico_controller", "not json"),
    "an array whose metadata is empty": _metadata_replaced(f"{CAMERA}/capture_time", "{}"),
    "head poses whose rows are gone": _without_head_pose_chunks,
    "root metadata that is a list": _metadata_replaced(".", "[]"),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_take_exits_1_with_one_line_about_the_take_and_no_traceback(take, tmp_path, damage):
    episode = _own_take(take, tmp_path)
    DAMAGE[damage](episode)
    code, out, err = _camera(episode, "--out", tmp_path / "review")
    assert code == 1 and out == ""
    assert err.splitlines()[-1].startswith("not solved: ") and "Traceback" not in err
    # The review folder is sound, and nothing went wrong with it.
    assert "review folder" not in err


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser reads a file whatever its permissions say")
def test_a_take_that_may_not_be_read_is_reported_as_the_take_and_not_as_the_review_folder(take, tmp_path):
    episode = _own_take(take, tmp_path)
    for chunk in _head_pose_chunks(episode):
        chunk.chmod(0)
    code, out, err = _camera(episode, "--out", tmp_path / "review")
    assert code == 1 and out == ""
    assert err.splitlines()[-1].startswith("not solved: ") and "Traceback" not in err
    assert "review folder" not in err


def _solve_fails_with(monkeypatch, failure):
    def fail(*args, **options):
        raise failure

    monkeypatch.setattr(cli, "run_camera_calibration", fail)


def test_a_failed_read_inside_the_take_is_said_to_be_the_takes_even_through_a_link(take, tmp_path, monkeypatch):
    (tmp_path / "link").symlink_to(take, target_is_directory=True)
    unreadable = take.resolve() / "pico_controller" / "zarr.json"
    _solve_fails_with(monkeypatch, PermissionError(13, "Permission denied", str(unreadable)))
    code, out, err = _camera(tmp_path / "link", "--out", tmp_path / "review")
    assert code == 1 and out == ""
    assert err == f"not solved: the take could not be read: [Errno 13] Permission denied: '{unreadable}'\n"


def test_a_failure_that_names_no_file_is_blamed_on_neither_the_take_nor_the_review_folder(
    take, tmp_path, monkeypatch
):
    _solve_fails_with(monkeypatch, OSError("the disk went away"))
    code, out, err = _camera(take, "--out", tmp_path / "review")
    assert code == 1 and out == ""
    assert err == "not solved: a file could not be read or written: the disk went away\n"


@pytest.mark.parametrize(
    "failure, detail",
    [
        (ValueError("Non-positive determinant in rotation matrix 0: [[0. 0. 0.]\n [0. 0. 0.]]"), "ValueError: "),
        (TypeError("pop expected at most 1 argument, got 2"), "TypeError: "),
        (KeyError("node_type"), "KeyError: "),
    ],
)
def test_an_error_the_library_has_no_words_for_is_one_line_that_names_it_blames_nothing_and_says_how_to_see_more(
    take, tmp_path, monkeypatch, caplog, failure, detail
):
    _solve_fails_with(monkeypatch, failure)
    with caplog.at_level(logging.DEBUG, logger="isaaccapture.egocap.calibrate_station"):
        code, out, err = _camera(take, "--out", tmp_path / "review")
    assert code == 1 and out == ""
    first_line = str(failure).splitlines()[0]
    # The tool cannot tell a damaged take from a fault of its own, so the line claims neither.
    assert err == (
        f"not solved: the solve failed in a way it has no words for ({detail}{first_line}); the take may be "
        "damaged, and --verbose shows where it failed\n"
    )
    (record,) = caplog.records
    assert record.levelno == logging.DEBUG and record.exc_info[1] is failure


#: The logger the tool and the calibration library log under.
LOG_ROOT = logging.getLogger("isaaccapture.egocap")


def _fault_in_the_library(*args, **options):
    logging.getLogger("isaaccapture.egocap.camera_pipeline").info("reached the solve")
    return None.picks


def test_verbose_shows_the_log_and_the_traceback_of_an_error_the_library_has_no_words_for(
    take, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "run_camera_calibration", _fault_in_the_library)
    code, out, err = _camera(take, "--out", tmp_path / "review", "--verbose")
    assert code == 1 and out == ""
    lines = err.splitlines()
    # The library's own records are shown, then the failure with the place in the code it came from.
    assert lines[0] == "INFO isaaccapture.egocap.camera_pipeline: reached the solve"
    assert lines[1].startswith("DEBUG isaaccapture.egocap.calibrate_station: ")
    assert lines[2] == "Traceback (most recent call last):"
    assert any("in _fault_in_the_library" in line for line in lines)
    assert lines[-2] == "AttributeError: 'NoneType' object has no attribute 'picks'"
    # The one line still closes the report, and no longer names the switch that is already on.
    assert lines[-1] == (
        "not solved: the solve failed in a way it has no words for (AttributeError: 'NoneType' object has no "
        "attribute 'picks'); the take may be damaged, and the log above shows where it failed"
    )


@pytest.fixture()
def log_level_of_its_own():
    # A level no run sets, so that one left changed shows whatever the tests before this one left behind.
    before = LOG_ROOT.level
    LOG_ROOT.setLevel(logging.ERROR)
    yield
    LOG_ROOT.setLevel(before)


@pytest.mark.usefixtures("log_level_of_its_own")
def test_without_verbose_the_log_stays_off_the_terminal_also_in_a_run_that_follows_a_verbose_one(
    take, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "run_camera_calibration", _fault_in_the_library)
    handlers = list(LOG_ROOT.handlers)
    code, _, err = _camera(take, "--out", tmp_path / "review", "--verbose")
    assert code == 1 and "Traceback" in err
    # A program that calls main() and goes on running gets its logging back as it was.
    assert LOG_ROOT.handlers == handlers and LOG_ROOT.level == logging.ERROR
    code, out, err = _camera(take, "--out", tmp_path / "review")
    assert code == 1 and out == ""
    assert err.startswith("not solved: the solve failed in a way it has no words for (AttributeError: ")
    assert err.count("\n") == 1


@pytest.mark.usefixtures("log_level_of_its_own")
def test_a_verbose_run_that_stops_on_an_argument_error_leaves_logging_as_it_found_it_too(take, tmp_path):
    handlers = list(LOG_ROOT.handlers)
    # This error is found after the arguments are parsed, so the log is already being shown when it stops the run.
    code, _, err = _camera(take, "--mode", "both", "--verbose", "--out", tmp_path / "review", role="wrist_left")
    assert code == 2 and "--role wrist_left takes only --mode intrinsic" in err
    assert LOG_ROOT.handlers == handlers and LOG_ROOT.level == logging.ERROR


def test_verbose_shows_the_librarys_log_of_a_rectification_on_stderr(take, calibrated, tmp_path):
    code, out, err = _main(
        "rectify",
        take,
        "--camera",
        f"ego={CAMERA}",
        "--calibration-dir",
        calibrated,
        "--encoder",
        "opencv_mp4v",
        "--out",
        tmp_path / "out" / "episode",
        "--verbose",
    )
    assert code == 0
    assert "INFO isaaccapture.egocap.rectify_take: " in err and "isaaccapture" not in out


def test_a_calibration_directory_that_cannot_be_written_exits_1_after_the_solve_is_reported(take, tmp_path):
    (tmp_path / "file").write_text("in the way")
    code, out, err = _camera(
        take,
        "--mode",
        "intrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        tmp_path / "file",
        "--install",
        "--operator",
        "Kim",
    )
    assert code == 1
    assert "Intrinsics: excellent" in out and "Installed" not in out
    assert "not installed: the calibration directory could not be written: " in err.splitlines()[-1]
    assert "Traceback" not in err


def test_nothing_is_installed_while_a_move_of_lens_files_is_unfinished_and_the_refusal_says_what_to_do(
    take, tmp_path
):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / station_store.ROLE_CHANGE_JOURNAL).write_text("{}")
    code, out, err = _camera(
        take,
        "--mode",
        "intrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        "Kim",
    )
    assert code == 1
    assert "Intrinsics: excellent" in out and "Installed" not in out
    assert err.splitlines()[-1] == f"not installed: {station_store.INSTALL_HELD}"
    assert "Traceback" not in err
    assert _files(calibration) == [station_store.ROLE_CHANGE_JOURNAL]


def test_a_video_that_declares_no_frame_count_still_reports_progress_every_so_many_frames():
    err = io.StringIO()
    progress = cli._Progress()
    with contextlib.redirect_stderr(err):
        for written in range(1, 251):
            progress.frames("side_camera", written, 0)
    assert err.getvalue().splitlines() == [
        "side_camera: 1 frames",
        "side_camera: 100 frames",
        "side_camera: 200 frames",
    ]


def _rectify(take, directory, *argv, cameras=(f"ego={CAMERA}",)):
    named = [arg for camera in cameras for arg in ("--camera", camera)]
    return _main("rectify", take, *named, "--calibration-dir", directory, "--encoder", "opencv_mp4v", *argv)


def _entry(out_dir, camera=CAMERA):
    return json.loads((out_dir / RECORD_NAME).read_text())["cameras"][camera]


def _rectified_line(entry, whose, size="640x480"):
    """A rectified camera's first line of the report, from the record written beside its video."""
    across, down = entry["field_of_view_deg"]
    return (
        f"{CAMERA}: rectified {FRAMES} frames with {whose} {HEAD_INTRINSICS} (pinhole), 640x480 to {size}, "
        f"field of view {across:.1f} by {down:.1f} degrees"
    )


def test_rectify_writes_no_copy_into_the_quarantine_folder_unless_it_is_told_where(tmp_path, calibrated):
    # A take the recorder set apart: "beside its session" would be among the takes in quarantine.
    quarantine = tmp_path / "recordings" / "_quarantine"
    take = _recorded_session(quarantine / "session") / "episode"
    synthetic.write_episode(take, frames=FRAMES)
    before = synthetic.tree_snapshot(tmp_path / "recordings")
    code, out, err = _rectify(take, calibrated)
    assert (code, out) == (1, "")
    assert err.strip() == (
        "not rectified: this take lies in the quarantine folder, where no copy is written beside it; say where "
        "to write one with --out"
    )
    assert synthetic.tree_snapshot(tmp_path / "recordings") == before
    # Told where, it writes there, and nothing in the quarantine folder.
    code, _out, _err = _rectify(take, calibrated, "--out", tmp_path / "copies" / "episode")
    assert code == 0 and _files(tmp_path / "copies" / "episode") == [f"{CAMERA}.mp4", RECORD_NAME]
    assert synthetic.tree_snapshot(tmp_path / "recordings") == before


#: What is said of a camera rectified with the station's calibration because the take's session held none.
STATION_USED = (
    f"  the take's session holds no {HEAD_INTRINSICS}, so the station's was used as it is now, which may not be "
    "the calibration the take was recorded under"
)
STATION_MOVED_ON = f"  the station's {HEAD_INTRINSICS} is another calibration by now; the take's own was used"
#: How the report says a copy was encoded by the writer these tests use, which has no quality to set.
ENCODED = "Encoded with opencv_mp4v"


def test_rectify_writes_a_rectified_copy_beside_the_session_and_only_reads_the_take(take, calibrated):
    before = synthetic.tree_snapshot(take.parent)
    code, out, err = _rectify(take, calibrated)
    assert code == 0
    copy = take.resolve().parent.with_name("session_rectified") / "episode"
    assert _files(copy) == [f"{CAMERA}.mp4", RECORD_NAME]
    entry = _entry(copy)
    assert entry["rectified"] is True and entry["frames"] == FRAMES and entry["image_size_wh"] == [640, 480]
    # The view asked for when nothing is: only what the camera supplies, no border, the default size.
    assert (entry["balance"], entry["fov_scale"], entry["allow_border"], entry["outside_share"]) == (
        0,
        1,
        False,
        0,
    )
    # This take's session holds no calibration, so the station's is used; the record and the report say so.
    assert entry["calibration_source"] == "station" and entry["calibration"]["file"] == HEAD_INTRINSICS
    assert out.splitlines() == [
        _rectified_line(entry, "the station's"),
        STATION_USED,
        ENCODED,
        f"Rectified copy: {copy}",
    ]
    assert f"{CAMERA}: {FRAMES} of {FRAMES} frames" in err and "Traceback" not in err
    assert synthetic.tree_snapshot(take.parent) == before


def test_rectify_takes_the_corrected_pictures_size_and_view_from_the_command_line(take, calibrated, tmp_path):
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify(
        take,
        calibrated,
        "--out",
        out_dir,
        "--out-size",
        "320x240",
        "--balance",
        "0.75",
        "--fov-scale",
        "1.25",
        "--allow-border",
    )
    assert code == 0
    entry = _entry(out_dir)
    assert entry["image_size_wh"] == [320, 240]
    assert (entry["balance"], entry["fov_scale"], entry["allow_border"]) == (0.75, 1.25, True)
    # A view this wide leaves pixels the camera never saw, and halving the picture skips source pixels: left
    # unsaid, the oversample is what the camera needs.
    assert entry["outside_share"] > 0 and entry["oversample"] == 2 and entry["table_size_wh"] == [640, 480]
    assert entry["source_pixels_per_output_pixel"]["worst"] <= 2.0
    assert out.splitlines()[:4] == [
        _rectified_line(entry, "the station's", "320x240"),
        STATION_USED,
        f"  {share_text(entry['outside_share'])} of the picture has no source pixel and is black",
        "  corrected at 640x480, an oversample of 2, then box-filtered down to the output size",
    ]
    video = cv2.VideoCapture(str(out_dir / f"{CAMERA}.mp4"))
    try:
        size = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        video.release()
    assert size == (320, 240)


@pytest.mark.parametrize(
    "given, used, said",
    [
        # As a station whose plan states no oversample records: one pass, which skips source pixels here.
        (["--oversample", "1"], 1, None),
        (
            ["--oversample", "2"],
            2,
            "  corrected at 320x240, an oversample of 2, then box-filtered down to the output size",
        ),
        (
            ["--oversample", "4"],
            4,
            "  corrected at 640x480, an oversample of 4, then box-filtered down to the output size",
        ),
        # Left unsaid: what this reduction needs.
        ([], 3, "  corrected at 480x360, an oversample of 3, then box-filtered down to the output size"),
    ],
)
def test_rectify_corrects_at_the_oversample_given_and_at_what_the_camera_needs_when_none_is(
    take, calibrated, tmp_path, given, used, said
):
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify(take, calibrated, "--out", out_dir, "--out-size", "160x120", *given)
    assert code == 0
    entry = _entry(out_dir)
    assert (entry["oversample"], entry["table_size_wh"]) == (used, [160 * used, 120 * used])
    assert entry["image_size_wh"] == [160, 120]
    plan = plan_rectification(
        load_intrinsics(calibrated / HEAD_INTRINSICS), (640, 480), OutputGeometry((160, 120), oversample=used)
    )
    assert entry["plan_id"] == plan.plan_id and entry["K"] == plan.K.tolist()
    assert (entry["source_pixels_per_output_pixel"]["worst"] > 2.0) == (used < 3)
    lines = out.splitlines()
    assert lines[:2] == [_rectified_line(entry, "the station's", "160x120"), STATION_USED]
    assert lines[2:] == ([said] if said else []) + [ENCODED, f"Rectified copy: {out_dir}"]
    video = cv2.VideoCapture(str(out_dir / f"{CAMERA}.mp4"))
    try:
        size = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        video.release()
    assert size == (160, 120)


@pytest.mark.parametrize(
    "given, reason",
    [
        (["--oversample", "0"], "argument --oversample: '0' is not a whole number of at least 1"),
        (["--oversample", "two"], "argument --oversample: 'two' is not a whole number of at least 1"),
        (["--oversample", "9"], "the corrected picture: the oversample must be a whole number from 1 to 8"),
        (
            ["--oversample", "5", "--out-size", "1024x768"],
            "the corrected picture: the output size times the oversample may be at most 4096 pixels a side, and "
            "1024x768 times 5 is more",
        ),
    ],
)
@pytest.mark.parametrize("command", ["rectify", "table"])
def test_an_oversample_no_bridge_could_divide_by_is_an_argument_error_before_anything_is_written(
    take, calibrated, tmp_path, command, given, reason
):
    if command == "rectify":
        code, out, err = _rectify(take, calibrated, "--out", tmp_path / "out" / "episode", *given)
    else:
        code, out, err = _table(calibrated, tmp_path / "t.icrmap", *given, source="640x480")
    assert code == 2 and out == "" and err.rstrip().endswith(reason)
    assert list(tmp_path.iterdir()) == [calibrated]


def test_rectify_names_the_stations_file_by_its_own_name_when_the_takes_lens_is_under_its_lens_name(
    take, calibrated, tmp_path
):
    episode = _own_take(take, tmp_path)
    # A session of a run that corrected another camera in this role: the role's own file is that corrected
    # picture's camera, and the lens it was corrected from is carried beside it.
    lens = rectify_helpers.good_record(K=rectify_helpers.camera_matrix(focal=520.0).tolist())
    applied = plan_rectification(
        load_intrinsics(calibrated / HEAD_INTRINSICS), (640, 480), OutputGeometry((640, 480))
    ).metadata()
    (episode.parent / RECORD_NAME).write_text(json.dumps({"version": 1, "cameras": {"another_camera": applied}}))
    (episode.parent / HEAD_INTRINSICS).write_text(json.dumps(applied))
    (episode.parent / HEAD_LENS_INTRINSICS).write_text(json.dumps(lens))
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify(episode, calibrated, "--out", out_dir)
    assert code == 0
    entry = _entry(out_dir)
    assert entry["calibration"]["file"] == HEAD_LENS_INTRINSICS and entry["source_K"][0][0] == 520.0
    across, down = entry["field_of_view_deg"]
    assert out.splitlines() == [
        f"{CAMERA}: rectified {FRAMES} frames with the take's own {HEAD_LENS_INTRINSICS} (pinhole), 640x480 to "
        f"640x480, field of view {across:.1f} by {down:.1f} degrees",
        STATION_MOVED_ON,
        ENCODED,
        f"Rectified copy: {out_dir}",
    ]


def test_rectify_takes_a_stated_camera_matrix_and_records_it_as_the_corrected_camera(take, calibrated, tmp_path):
    out_dir = tmp_path / "out" / "episode"
    code, _, err = _rectify(take, calibrated, "--out", out_dir, "--matrix", 640, 650, 320, 240)
    assert code == 0, err
    assert _entry(out_dir)["K"] == [[640.0, 0.0, 320.0], [0.0, 650.0, 240.0], [0.0, 0.0, 1.0]]


def test_rectify_refuses_a_view_that_leaves_borders_unless_they_are_allowed_and_leaves_nothing_behind(
    take, calibrated, tmp_path
):
    code, out, err = _rectify(take, calibrated, "--out", tmp_path / "out" / "episode", "--balance", "1")
    assert code == 1 and out == ""
    assert re.fullmatch(
        rf"not rectified: no camera video could be rectified \({CAMERA}: \d+\.\d% of the corrected picture has no "
        r"source pixel; lower the balance or the field-of-view scale, or allow borders\)\n",
        err,
    )
    assert list(tmp_path.iterdir()) == [calibrated]


def test_rectify_uses_the_intrinsics_frozen_in_the_takes_own_session_and_says_when_the_station_has_others(
    take, calibrated, tmp_path
):
    episode = _own_take(take, tmp_path)
    # The session holds the calibration the take was recorded under; the station has been calibrated again
    # since and holds another focal length.
    frozen = rectify_helpers.good_record(K=rectify_helpers.camera_matrix(focal=520.0).tolist())
    (episode.parent / HEAD_INTRINSICS).write_text(json.dumps(frozen))
    before = _untouched(episode.parent)
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify(episode, calibrated, "--out", out_dir)
    assert code == 0
    entry = _entry(out_dir)
    assert entry["calibration_source"] == "session" and entry["source_K"][0][0] == 520.0
    assert out.splitlines() == [
        _rectified_line(entry, "the take's own"),
        STATION_MOVED_ON,
        ENCODED,
        f"Rectified copy: {out_dir}",
    ]
    assert _untouched(episode.parent) == before


@pytest.mark.parametrize(
    "station", ["the same calibration written out again", "no calibration", "an unreadable one"]
)
def test_rectify_with_the_takes_own_intrinsics_says_nothing_of_a_station_that_has_no_other_calibration(
    take, calibrated, tmp_path, station
):
    episode = _own_take(take, tmp_path)
    record = rectify_helpers.good_record()
    (episode.parent / HEAD_INTRINSICS).write_text(json.dumps(record))
    # The same lens under other bytes: keys in another order, and a note the solve did not write.
    again = json.dumps(dict(reversed(list(record.items()))) | {"note": "copied"}, indent=2)
    if station == "no calibration":
        (calibrated / HEAD_INTRINSICS).unlink()
    else:
        (calibrated / HEAD_INTRINSICS).write_text(again if station.startswith("the same") else "{")
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify(episode, calibrated, "--out", out_dir)
    assert code == 0
    assert out.splitlines() == [
        _rectified_line(_entry(out_dir), "the take's own"),
        ENCODED,
        f"Rectified copy: {out_dir}",
    ]


def test_rectify_does_not_fall_back_to_the_station_when_the_takes_own_intrinsics_cannot_be_read(
    take, calibrated, tmp_path
):
    episode = _own_take(take, tmp_path)
    (episode.parent / HEAD_INTRINSICS).write_text("{")
    code, out, err = _rectify(episode, calibrated, "--out", tmp_path / "out" / "episode")
    assert code == 1 and out == ""
    assert err == (
        f"not rectified: no camera video could be rectified ({CAMERA}: {HEAD_INTRINSICS} is not valid JSON)\n"
    )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("where", ["session", "episode"])
def test_rectify_refuses_a_take_whose_video_was_recorded_already_corrected(take, calibrated, tmp_path, where):
    episode = _own_take(take, tmp_path)
    # The capture stack leaves this record in a session whose video it corrected; an offline copy in its episode.
    holder = episode.parent if where == "session" else episode
    (holder / RECORD_NAME).write_text(json.dumps({"version": 1, "cameras": {CAMERA: {"rectified": True}}}))
    code, out, err = _rectify(episode, calibrated, "--out", tmp_path / "out" / "episode")
    assert code == 1 and out == ""
    assert err == (
        f"not rectified: no camera video could be rectified ({CAMERA}: this video was recorded already "
        "corrected)\n"
    )
    assert not (tmp_path / "out").exists()


def test_rectify_says_for_each_camera_it_left_out_why(take, calibrated, tmp_path):
    # A take with more videos than calibrations: one more named, one nobody named.
    session = _own_take(take, tmp_path, "session").parent
    for extra in ("side_camera", "spare_camera"):
        shutil.copy(take / f"{CAMERA}.mp4", session / "episode" / f"{extra}.mp4")
    (calibrated / LEFT_WRIST_INTRINSICS).write_text("{")
    (calibrated / RIGHT_WRIST_INTRINSICS).write_text(json.dumps(rectify_helpers.good_record()))
    code, out, _ = _rectify(
        session / "episode",
        calibrated,
        cameras=(f"ego={CAMERA}", "wrist_left=side_camera", "wrist_right=absent_camera"),
    )
    assert code == 0
    lines = out.splitlines()
    assert lines[0].startswith(f"{CAMERA}: rectified {FRAMES} frames with the station's {HEAD_INTRINSICS}")
    assert lines[2:5] == [
        f"side_camera: left out: {LEFT_WRIST_INTRINSICS} is not valid JSON",
        "spare_camera: left out: no camera role was given for this video",
        "absent_camera: left out: the take has no video of this camera",
    ]
    assert _files(tmp_path / "session_rectified" / "episode") == [f"{CAMERA}.mp4", RECORD_NAME]


def test_rectify_passes_on_the_librarys_reason_for_a_camera_whose_calibration_is_for_another_size(
    take, calibrated, tmp_path
):
    session = _own_take(take, tmp_path, "session").parent
    shutil.copy(take / f"{CAMERA}.mp4", session / "episode" / "side_camera.mp4")
    (calibrated / LEFT_WRIST_INTRINSICS).write_text(
        json.dumps(rectify_helpers.good_record(image_size_wh=[1280, 720]))
    )
    code, out, _ = _rectify(session / "episode", calibrated, cameras=(f"ego={CAMERA}", "wrist_left=side_camera"))
    assert code == 0
    assert (
        "side_camera: left out: the calibration was solved at 1280x720, which is not the 640x480 picture\n" in out
    )


def test_rectify_refuses_an_output_that_already_exists(take, calibrated, tmp_path):
    arguments = (take, calibrated, "--out", tmp_path / "out" / "episode")
    assert _rectify(*arguments)[0] == 0
    kept = synthetic.tree_snapshot(tmp_path / "out")
    code, out, err = _rectify(*arguments)
    assert code == 1 and out == ""
    assert err == "not rectified: episode already exists; a rectified episode is never replaced\n"
    assert synthetic.tree_snapshot(tmp_path / "out") == kept


@pytest.mark.parametrize("where", ["episode/rectified", "rectified", "."])
def test_rectify_refuses_an_output_inside_the_recording(take, calibrated, where):
    before = synthetic.tree_snapshot(take.parent)
    code, out, err = _rectify(take, calibrated, "--out", take.parent / where)
    assert code == 1 and out == ""
    assert err == "not rectified: a rectified copy must be written outside the recorded session\n"
    assert synthetic.tree_snapshot(take.parent) == before


def test_rectify_with_a_calibration_in_neither_the_session_nor_the_station_exits_1_naming_the_file(take, tmp_path):
    code, out, err = _rectify(take, tmp_path / "calibration", "--out", tmp_path / "out" / "episode")
    assert code == 1 and out == ""
    assert err == (
        f"not rectified: no camera video could be rectified ({CAMERA}: neither the take's session nor the "
        f"station holds {HEAD_INTRINSICS})\n"
    )
    assert list(tmp_path.iterdir()) == []


def test_rectify_refuses_a_calibration_the_gates_do_not_trust_and_says_which_gate(take, calibrated, tmp_path):
    (calibrated / HEAD_INTRINSICS).write_text(json.dumps(rectify_helpers.good_record(rms_calibrate_camera=0.8)))
    code, _, err = _rectify(take, calibrated, "--out", tmp_path / "out" / "e")
    assert code == 1
    assert "the solve error is 0.80 px, and rectification needs one under 0.5 px" in err
    assert not (tmp_path / "out").exists()


def test_rectify_refuses_a_directory_that_is_not_a_take(calibrated, tmp_path):
    code, _, err = _main(
        "rectify", tmp_path / "nowhere", "--camera", f"ego={CAMERA}", "--calibration-dir", calibrated
    )
    assert code == 1 and err == "not rectified: nowhere is not a recorded episode\n"


@pytest.mark.parametrize(
    "bad",
    [
        [],
        ["--camera", CAMERA],
        ["--camera", f"nose={CAMERA}"],
        ["--camera", "ego="],
        ["--camera", f"ego={CAMERA}", "--camera", "ego=side_camera"],
        ["--camera", f"ego={CAMERA}", "--camera", f"wrist_left={CAMERA}"],
        ["--camera", f"ego={CAMERA}", "--out-size", "640"],
        ["--camera", f"ego={CAMERA}", "--encoder", "film"],
        ["--camera", f"ego={CAMERA}", "--balance", "half"],
        ["--camera", f"ego={CAMERA}", "--fov-scale", "nan"],
        ["--camera", f"ego={CAMERA}", "--alpha", "0.6"],
    ],
)
def test_rectify_argument_errors_exit_2_before_anything_is_read_or_written(take, calibrated, tmp_path, bad):
    code, out, err = _main(
        "rectify", take, "--calibration-dir", calibrated, "--out", tmp_path / "out" / "episode", *bad
    )
    assert code == 2 and out == "" and "error: " in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "asked, said",
    [
        (["--out-size", "641x481"], "the output size must be even in both directions, and 641x481 is not"),
        (["--out-size", "640x481"], "the output size must be even in both directions, and 640x481 is not"),
        (["--out-size", "0x480"], "the output size must be two positive whole numbers of pixels"),
        (["--out-size", "8000x6000"], "the output size may be at most 4096 pixels a side"),
        (["--balance", "1.5"], "the balance must be a number from 0 (only what the camera supplies) to 1"),
        (["--balance", "-0.1"], "the balance must be a number from 0"),
        (["--fov-scale", "0"], "the field-of-view scale must be a number above 0"),
    ],
)
@pytest.mark.parametrize("encoder", [[], ["--encoder", "opencv_mp4v"]])
def test_a_corrected_picture_no_encoder_or_plan_can_make_is_refused_in_words_before_any_work_and_leaves_nothing(
    take, calibrated, tmp_path, asked, said, encoder
):
    before = _untouched(tmp_path)
    code, out, err = _main(
        "rectify",
        take,
        "--camera",
        f"ego={CAMERA}",
        "--calibration-dir",
        calibrated,
        "--out",
        tmp_path / "out" / "episode",
        *encoder,
        *asked,
    )
    # With ffmpeg there and its encoder chosen, too: the size never reaches a writer that would fail on it.
    assert code == 2 and out == ""
    assert f"error: the corrected picture: {said}" in err and err.startswith("usage:")
    assert _untouched(tmp_path) == before


@pytest.mark.parametrize("encoder", [[], ["--encoder", "ffmpeg_h264"], ["--encoder", "ffmpeg_h264_nvenc"]])
def test_rectify_with_an_ffmpeg_encoder_and_no_ffmpeg_on_path_says_so_before_anything_is_written(
    take, calibrated, tmp_path, monkeypatch, encoder
):
    asked = _programs_on_path(monkeypatch)
    code, out, err = _main(
        "rectify",
        take,
        "--camera",
        f"ego={CAMERA}",
        "--calibration-dir",
        calibrated,
        "--out",
        tmp_path / "out" / "episode",
        *encoder,
    )
    name = encoder[1] if encoder else "ffmpeg_h264"
    assert code == 1 and out == ""
    assert err == (
        f"not rectified: the {name} encoder needs ffmpeg on PATH; install it or pass --encoder opencv_mp4v\n"
    )
    assert asked == ["ffmpeg"] and not (tmp_path / "out").exists()


def test_rectify_with_the_opencv_encoder_does_not_ask_for_ffmpeg(take, calibrated, tmp_path, monkeypatch):
    asked = _programs_on_path(monkeypatch)
    out_dir = tmp_path / "out" / "episode"
    code, _, _ = _rectify(take, calibrated, "--out", out_dir)
    assert code == 0 and asked == []
    assert _files(out_dir) == [f"{CAMERA}.mp4", RECORD_NAME]


class _AcceptingWriter:
    """A video writer that takes every frame and writes nothing."""

    def write(self, frame):
        pass

    def release(self):
        pass


@pytest.fixture()
def writers_asked_for(monkeypatch):
    """What the library asked each video writer for, with writers that write nothing."""
    asked = []

    def create(encoder, path, width, height, fps, source_config=None):
        asked.append((encoder, source_config))
        return _AcceptingWriter()

    # The library's own lookup finds ffmpeg whatever the machine has, with every encoder: only the encoding is
    # left out.
    monkeypatch.setattr(rectify_take.shutil, "which", lambda program: f"/usr/bin/{program}")
    monkeypatch.setattr(rectify_take, "_ffmpeg_encoders", lambda program: None, raising=False)
    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    return asked


def _rectify_with(take, directory, out_dir, *argv):
    return _main(
        "rectify", take, "--camera", f"ego={CAMERA}", "--calibration-dir", directory, "--out", out_dir, *argv
    )


def test_rectify_without_a_quality_writes_h264_at_the_quality_a_station_records_at_and_says_so(
    take, calibrated, tmp_path, writers_asked_for
):
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify_with(take, calibrated, out_dir)
    assert code == 0 and DEFAULT_QUALITY == 12
    assert writers_asked_for == [("ffmpeg_h264", {"video_encoder_options": {"crf": 12}})]
    assert out.splitlines()[-2:] == ["Encoded with ffmpeg_h264 at quality 12", f"Rectified copy: {out_dir}"]
    assert json.loads((out_dir / RECORD_NAME).read_text())["encoder"] == {"name": "ffmpeg_h264", "quality": 12}


@pytest.mark.parametrize(
    "encoder, quality",
    [("ffmpeg_h264", 1), ("ffmpeg_h264", 28), ("ffmpeg_h264_nvenc", 1), ("ffmpeg_h264_nvenc", 51)],
)
def test_rectify_writes_at_the_quality_given_with_the_encoder_given(
    take, calibrated, tmp_path, writers_asked_for, encoder, quality
):
    out_dir = tmp_path / "out" / "episode"
    code, out, _ = _rectify_with(take, calibrated, out_dir, "--encoder", encoder, "--quality", quality)
    assert code == 0
    assert writers_asked_for == [(encoder, {"video_encoder_options": {"crf": quality}})]
    assert out.splitlines()[-2] == f"Encoded with {encoder} at quality {quality}"


@pytest.mark.parametrize(
    "given, said",
    [
        (
            ["--encoder", "opencv_mp4v", "--quality", "12"],
            "--quality: the video encoder 'opencv_mp4v' has no quality to set; leave the quality out, or choose "
            "ffmpeg_h264 or ffmpeg_h264_nvenc",
        ),
        (
            ["--quality", "52"],
            "--quality: the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) "
            "for the video encoder 'ffmpeg_h264'",
        ),
        # At 0 the software encoder writes a stream most players refuse; the hardware encoder chooses for itself.
        (["--quality", "0"], "--quality: the quality must be a whole number from 1 (the best picture) to 51"),
        (
            ["--encoder", "ffmpeg_h264_nvenc", "--quality", "0"],
            "--quality: the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) "
            "for the video encoder 'ffmpeg_h264_nvenc'",
        ),
        (["--quality", "high"], "argument --quality: 'high' is not a whole number written in plain digits"),
        (["--quality", "12.5"], "argument --quality: '12.5' is not a whole number written in plain digits"),
        # Each of these Python would read as 30, or as some number: a quality is taken only as it is written.
        (["--quality", " 30"], "argument --quality: ' 30' is not a whole number written in plain digits"),
        (["--quality", "+30"], "argument --quality: '+30' is not a whole number written in plain digits"),
        (["--quality", "030"], "argument --quality: '030' is not a whole number written in plain digits"),
        (["--quality", "3_0"], "argument --quality: '3_0' is not a whole number written in plain digits"),
        # The digits three and zero of another script.
        (
            ["--quality", "\uff13\uff10"],
            "argument --quality: '\uff13\uff10' is not a whole number written in plain digits",
        ),
        (["--quality", "-1"], "argument --quality: '-1' is not a whole number written in plain digits"),
        (["--quality", "1e1"], "argument --quality: '1e1' is not a whole number written in plain digits"),
        (["--quality", ""], "argument --quality: '' is not a whole number written in plain digits"),
    ],
)
def test_a_quality_the_encoder_cannot_honour_is_an_argument_error_before_anything_is_read_or_written(
    take, calibrated, tmp_path, writers_asked_for, given, said
):
    before = _untouched(tmp_path)
    code, out, err = _rectify_with(take, calibrated, tmp_path / "out" / "episode", *given)
    assert code == 2 and out == ""
    assert f"error: {said}" in err and err.startswith("usage:")
    assert writers_asked_for == [] and _untouched(tmp_path) == before


def test_the_help_of_rectify_states_the_default_quality_and_each_encoders_range(capsys):
    with pytest.raises(SystemExit):
        cli.main(["rectify", "--help"])
    told = " ".join(capsys.readouterr().out.split())
    assert "1 to 51 for ffmpeg_h264, 1 to 51 for ffmpeg_h264_nvenc" in told
    assert "(default 12, which is what a station records at)" in told
    assert "0 is not taken: the stream written at it is one most players refuse" in told
    assert "written in plain digits" in told


@pytest.fixture()
def fisheye_station(tmp_path):
    """A calibration directory whose head camera is a fisheye that passes every rectification gate."""
    directory = tmp_path / "calibration"
    directory.mkdir()
    (directory / HEAD_INTRINSICS).write_text(json.dumps(rectify_helpers.fisheye_record()))
    return directory


#: The synthetic fisheye's own picture size.
FISHEYE_SOURCE = "x".join(str(side) for side in rectify_helpers.FISHEYE_SIZE)


def _table(directory, out, *argv, role="ego", source=FISHEYE_SOURCE):
    return _main(
        "table", "--role", role, "--source-size", source, "--calibration-dir", directory, "--out", out, *argv
    )


def _halved(**changes):
    """The synthetic fisheye as a solve on its stream after a box downscale by two would state it."""
    K = rectify_helpers.FISHEYE_K.copy()
    K[:2, :] /= 2.0
    K[:2, 2] -= 0.25
    return rectify_helpers.fisheye_record(K=K.tolist(), image_size_wh=[320, 248], **changes)


def test_table_writes_the_plan_of_the_stations_fisheye_as_a_file_the_bridges_reader_accepts(
    fisheye_station, tmp_path
):
    out = tmp_path / "head.icrmap"
    code, printed, err = _table(fisheye_station, out, "--out-size", "480x360")
    assert code == 0 and err == ""
    plan = plan_rectification(
        load_intrinsics(fisheye_station / HEAD_INTRINSICS),
        rectify_helpers.FISHEYE_SIZE,
        OutputGeometry((480, 360)),
    )
    table = read_remap_table(out)
    assert (
        (table.source_size_wh, table.output_size_wh)
        == (plan.source_size_wh, plan.size_wh)
        == ((640, 496), (480, 360))
    )
    assert np.array_equal(table.map_x, plan.map_x) and np.array_equal(table.map_y, plan.map_y)
    # The header, field by field as the bridge's reader takes it: magic, header size, the two sizes, flags,
    # the payload's hash and a reserved zero, with the payload after it and nothing more.
    content = out.read_bytes()
    assert struct.unpack("<8s6I2Q", content[:48]) == (
        b"ICRMAP01",
        48,
        640,
        496,
        480,
        360,
        0,
        int(table.fnv1a64, 16),
        0,
    )
    assert len(content) == 48 + 8 * 480 * 360
    assert content[48:] == np.stack([plan.map_x, plan.map_y], axis=-1).astype("<f4").tobytes()

    K, figures = plan.K, plan.figures()
    across, down = figures["field_of_view_deg"]
    pixels = figures["source_pixels_per_output_pixel"]
    reach = figures["field_angle_deg"]["view"]
    assert printed.splitlines() == [
        f"Table: {out}",
        f"  {len(content)} bytes, payload hash {table.fnv1a64} (FNV-1a 64-bit)",
        "  source 640x496, output 480x360",
        f"  calibration {HEAD_INTRINSICS} (fisheye), divisor 1 (the calibration declares none)",
        f"  output camera: fx {K[0, 0]:.2f}  fy {K[1, 1]:.2f}  cx {K[0, 2]:.2f}  cy {K[1, 2]:.2f}",
        f"  field of view {across:.1f} by {down:.1f} degrees",
        f"  looks up to {reach:.0f} degrees off the lens's axis; the calibration does not say how far out it saw "
        "the board",
        f"  source pixels per output pixel: {pixels['centre']:.2f} at the centre, {pixels['worst']:.2f} at most",
        "  without a source pixel: 0% of the picture",
        f"  plan {plan.plan_id}",
        f"Bridge: --stream NAME=TRACK --gpu-step NAME:rectify={out.resolve()}",
    ]
    # Nothing but the table: no temporary file is left beside it.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["calibration", "head.icrmap"]


def test_table_at_an_oversample_makes_a_larger_picture_and_says_the_divisor_the_bridge_stream_needs(
    fisheye_station, tmp_path
):
    out = tmp_path / "head.icrmap"
    code, printed, err = _table(fisheye_station, out, "--out-size", "160x120", "--oversample", "3")
    assert code == 0 and err == ""
    plan = plan_rectification(
        load_intrinsics(fisheye_station / HEAD_INTRINSICS),
        rectify_helpers.FISHEYE_SIZE,
        OutputGeometry((160, 120), oversample=3),
    )
    table = read_remap_table(out)
    # The table's own picture is three times the output a side; the bridge's divisor brings it down.
    assert (table.source_size_wh, table.output_size_wh) == ((640, 496), (480, 360))
    assert np.array_equal(table.map_x, plan.map_x) and np.array_equal(table.map_y, plan.map_y)
    assert struct.unpack("<8s6I2Q", out.read_bytes()[:48])[2:6] == (640, 496, 480, 360)
    K, figures = plan.K, plan.figures()
    across, down = figures["field_of_view_deg"]
    pixels = figures["source_pixels_per_output_pixel"]
    reach = figures["field_angle_deg"]["view"]
    assert pixels["worst"] <= 2.0 and plan.warnings == ()
    assert printed.splitlines() == [
        f"Table: {out}",
        f"  {48 + 8 * 480 * 360} bytes, payload hash {table.fnv1a64} (FNV-1a 64-bit)",
        "  source 640x496, output 160x120",
        "  oversample 3: the table makes 480x360, which the bridge shrinks by 3 to the output",
        f"  calibration {HEAD_INTRINSICS} (fisheye), divisor 1 (the calibration declares none)",
        f"  output camera: fx {K[0, 0]:.2f}  fy {K[1, 1]:.2f}  cx {K[0, 2]:.2f}  cy {K[1, 2]:.2f}",
        f"  field of view {across:.1f} by {down:.1f} degrees",
        f"  looks up to {reach:.0f} degrees off the lens's axis; the calibration does not say how far out it saw "
        "the board",
        f"  source pixels per pixel of the table's picture: {pixels['centre']:.2f} at the centre, "
        f"{pixels['worst']:.2f} at most",
        "  without a source pixel: 0% of the picture",
        f"  plan {plan.plan_id}",
        f"Bridge: --stream NAME=TRACK:3 --gpu-step NAME:rectify={out.resolve()}",
    ]
    # The output camera printed is the published picture's: the one a plan without the oversample gives.
    plain = plan_rectification(
        load_intrinsics(fisheye_station / HEAD_INTRINSICS),
        rectify_helpers.FISHEYE_SIZE,
        OutputGeometry((160, 120)),
    )
    assert np.array_equal(plain.K, plan.K)


def test_table_is_the_size_of_the_source_unless_another_is_asked_for_and_takes_the_view_from_the_command_line(
    fisheye_station, tmp_path
):
    out = tmp_path / "head.icrmap"
    code, printed, _ = _table(fisheye_station, out, "--balance", "0.4", "--fov-scale", "0.9", "--allow-border")
    assert code == 0
    table = read_remap_table(out)
    assert table.output_size_wh == table.source_size_wh == (640, 496)
    plan = plan_rectification(
        load_intrinsics(fisheye_station / HEAD_INTRINSICS),
        (640, 496),
        OutputGeometry((640, 496), balance=0.4, fov_scale=0.9, allow_border=True),
    )
    assert np.array_equal(table.map_x, plan.map_x) and f"  plan {plan.plan_id}\n" in printed


def test_table_takes_a_stated_camera_matrix_in_place_of_the_balance_and_the_scale(fisheye_station, tmp_path):
    lens = load_intrinsics(fisheye_station / HEAD_INTRINSICS)
    fitted = plan_rectification(lens, (640, 496), OutputGeometry((640, 496))).K
    # A narrower view than the fitted one, with pixels that are not square: a view only a matrix can state.
    fx, fy, cx, cy = 1.25 * fitted[0, 0], 1.2 * fitted[1, 1], fitted[0, 2], fitted[1, 2]
    out = tmp_path / "head.icrmap"
    code, printed, _ = _table(fisheye_station, out, "--matrix", fx, fy, cx, cy)
    assert code == 0
    stated = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
    plan = plan_rectification(lens, (640, 496), OutputGeometry((640, 496), K=stated))
    table = read_remap_table(out)
    assert np.array_equal(table.map_x, plan.map_x) and np.array_equal(table.map_y, plan.map_y)
    assert np.array_equal(plan.K, np.array(stated)) and f"  plan {plan.plan_id}\n" in printed


def test_table_prints_the_planners_warnings_and_the_share_left_without_a_source_pixel(fisheye_station, tmp_path):
    # A calibration that saw the board only near the axis, asked for the lens's whole view at a small size.
    near = rectify_helpers.fisheye_record(max_field_angle_deg=30.0)
    (fisheye_station / HEAD_INTRINSICS).write_text(json.dumps(near))
    code, printed, _ = _table(
        fisheye_station, tmp_path / "t.icrmap", "--out-size", "160x120", "--balance", "1", "--allow-border"
    )
    # Warnings are not refusals: the table is written, and each is printed with the figures.
    assert code == 0 and read_remap_table(tmp_path / "t.icrmap").output_size_wh == (160, 120)
    assert re.search(r"\n  without a source pixel: [1-9]\d*(\.\d+)?% of the picture\n", printed)
    assert re.search(
        r"\n  looks up to \d+ degrees off the lens's axis; the calibration saw the board out to 30\n", printed
    )
    assert re.search(
        r"\n  warning: one pass of the correction covers up to \d+\.\d source pixels a pixel: it skips detail "
        r"there, so fine texture will shimmer; an oversample of [2-8] avoids it\n",
        printed,
    )
    # Planned as asked all the same: one pass, and a bridge stream that divides by nothing.
    assert (
        printed.splitlines()[-1] == f"Bridge: --stream NAME=TRACK --gpu-step NAME:rectify={tmp_path / 't.icrmap'}"
    )
    assert re.search(
        r"\n  warning: the corrected picture looks up to \d+ degrees off the lens's axis, and the calibration "
        r"saw the board only out to 30 degrees: ",
        printed,
    )


@pytest.mark.parametrize(
    "stamp, given, declared",
    [
        ({"divisor": 2, "source_size_wh": [640, 496]}, [], "divisor 2 from the calibration's stream stamp"),
        (None, ["--calibration-divisor", "2"], "divisor 2 as given"),
        # A number given stands in for the stamp's, here a stamp that is wrong for this picture.
        ({"divisor": 4}, ["--calibration-divisor", "2"], "divisor 2 as given"),
    ],
)
def test_table_scales_a_calibration_solved_on_a_shrunk_stream_by_the_divisor_stamped_or_given(
    fisheye_station, tmp_path, stamp, given, declared
):
    (fisheye_station / HEAD_INTRINSICS).write_text(json.dumps(_halved(stream=stamp)))
    out = tmp_path / "head.icrmap"
    code, printed, _ = _table(fisheye_station, out, *given)
    assert code == 0 and f"  calibration {HEAD_INTRINSICS} (fisheye), {declared}\n" in printed
    # The same table as the calibration at full size gives, to within the rounding of the halved numbers.
    (fisheye_station / HEAD_INTRINSICS).write_text(json.dumps(rectify_helpers.fisheye_record()))
    assert _table(fisheye_station, tmp_path / "full.icrmap")[0] == 0
    halved, full = read_remap_table(out), read_remap_table(tmp_path / "full.icrmap")
    assert np.allclose(halved.map_x, full.map_x, atol=1e-3) and np.allclose(halved.map_y, full.map_y, atol=1e-3)


@pytest.mark.parametrize(
    "stamp, given, said",
    [
        (None, [], "the calibration was solved at 320x248, which is not the 640x496 picture"),
        (
            {"divisor": 4},
            [],
            "the calibration was solved at 320x248, which is not the 640x496 picture divided by 4",
        ),
        ({"divisor": 2}, ["--calibration-divisor", "1"], "which is not the 640x496 picture"),
        ({"divisor": "two"}, [], "the calibration divisor must be a whole number of at least 1"),
        # Null is not "declares none": the launcher refuses a start over this file, and so does the table.
        ({"divisor": None}, [], "the calibration divisor must be a whole number of at least 1"),
    ],
)
def test_table_refuses_a_calibration_whose_size_is_not_the_sources_by_the_declared_divisor_and_writes_nothing(
    fisheye_station, tmp_path, stamp, given, said
):
    (fisheye_station / HEAD_INTRINSICS).write_text(json.dumps(_halved(stream=stamp)))
    code, printed, err = _table(fisheye_station, tmp_path / "head.icrmap", *given)
    assert code == 1 and printed == ""
    assert err.startswith("not written: ") and said in err and err.count("\n") == 1
    assert [path.name for path in tmp_path.iterdir()] == ["calibration"]


def test_table_refusals_are_one_line_in_the_librarys_words_and_nothing_is_written(fisheye_station, tmp_path):
    out = tmp_path / "head.icrmap"
    # A view that leaves borders, which were not allowed.
    code, printed, err = _table(fisheye_station, out, "--balance", "1")
    assert code == 1 and printed == ""
    assert re.fullmatch(
        r"not written: \d+(\.\d+)?% of the corrected picture has no source pixel; lower the balance or the "
        r"field-of-view scale, or allow borders\n",
        err,
    )
    # A role the station has no calibration for.
    assert _table(fisheye_station, out, role="wrist_left") == (
        1,
        "",
        f"not written: {LEFT_WRIST_INTRINSICS} could not be read\n",
    )
    # A calibration the gates do not trust.
    (fisheye_station / LEFT_WRIST_INTRINSICS).write_text(
        json.dumps(rectify_helpers.fisheye_record(rms_calibrate_camera=0.8))
    )
    code, _, err = _table(fisheye_station, out, role="wrist_left")
    assert code == 1 and "the solve error is 0.80 px, and rectification needs one under 0.5 px" in err
    assert not out.exists()


def test_table_refuses_a_source_the_gpu_step_cannot_take_and_leaves_no_file(fisheye_station, tmp_path):
    odd = rectify_helpers.fisheye_record(image_size_wh=[641, 497])
    (fisheye_station / HEAD_INTRINSICS).write_text(json.dumps(odd))
    out = tmp_path / "head.icrmap"
    code, printed, err = _table(fisheye_station, out, "--out-size", "480x360", source="641x497")
    assert code == 1 and printed == ""
    assert err == (
        "not written: head.icrmap: the GPU step corrects pictures with an even width and height, and the "
        "source is 641x497\n"
    )
    assert [path.name for path in tmp_path.iterdir()] == ["calibration"]


def test_table_replaces_an_earlier_table_and_no_other_file(fisheye_station, tmp_path):
    out = tmp_path / "head.icrmap"
    assert _table(fisheye_station, out, "--out-size", "480x360")[0] == 0
    assert _table(fisheye_station, out, "--out-size", "320x240")[0] == 0
    assert read_remap_table(out).output_size_wh == (320, 240)
    # A calibration named by mistake is somebody's only copy, and is not renamed over.
    installed = (fisheye_station / HEAD_INTRINSICS).read_bytes()
    code, printed, err = _table(fisheye_station, fisheye_station / HEAD_INTRINSICS)
    assert code == 1 and printed == ""
    assert err == (
        f"not written: {HEAD_INTRINSICS} is not a remap table; only an earlier table is replaced, so name "
        "another file or remove this one\n"
    )
    assert (fisheye_station / HEAD_INTRINSICS).read_bytes() == installed
    # Nor is a directory, or half a table.
    (tmp_path / "folder").mkdir()
    out.write_bytes(out.read_bytes()[:100])
    for place in (tmp_path / "folder", out):
        code, _, err = _table(fisheye_station, place)
        assert code == 1 and err.startswith(f"not written: {place.name} ") and "only an earlier table" in err
    assert out.stat().st_size == 100


def test_table_does_not_make_the_directory_it_is_told_to_write_into(fisheye_station, tmp_path):
    code, printed, err = _table(fisheye_station, tmp_path / "tables" / "head.icrmap")
    assert code == 1 and printed == ""
    assert err == f"not written: the directory {tmp_path / 'tables'} does not exist\n"
    assert not (tmp_path / "tables").exists()


def test_table_reads_the_stations_calibration_directory_from_the_environment_when_none_is_named(
    fisheye_station, tmp_path, monkeypatch
):
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(fisheye_station))
    monkeypatch.chdir(tmp_path)
    code, printed, _ = _main("table", "--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "head.icrmap")
    assert code == 0 and printed.startswith("Table: head.icrmap\n")
    # The bridge is started from another directory, so the path it is given is the whole one.
    assert printed.endswith(f"--gpu-step NAME:rectify={(tmp_path / 'head.icrmap').resolve()}\n")
    assert read_remap_table(tmp_path / "head.icrmap").source_size_wh == rectify_helpers.FISHEYE_SIZE


@pytest.mark.parametrize(
    "bad, said",
    [
        (["--role", "ego", "--source-size", FISHEYE_SOURCE], "--out"),
        (["--role", "ego", "--out", "t.icrmap"], "--source-size"),
        (["--source-size", FISHEYE_SOURCE, "--out", "t.icrmap"], "--role"),
        (["--role", "nose", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap"], "argument --role"),
        (["--role", "ego", "--source-size", "640", "--out", "t.icrmap"], "argument --source-size"),
        (
            ["--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap", "--calibration-divisor", "0"],
            "argument --calibration-divisor",
        ),
        (
            ["--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap", "--out-size", "481x360"],
            "the corrected picture: the output size must be even in both directions, and 481x360 is not",
        ),
        (
            ["--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap", "--balance", "2"],
            "the corrected picture: the balance must be a number from 0",
        ),
        (
            ["--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap"]
            + ["--matrix", "400", "400", "320"],
            "argument --matrix: expected 4 arguments",
        ),
        (
            ["--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap"]
            + ["--matrix", "0", "400", "320", "248"],
            "the corrected picture: the output camera matrix must be 3x3 with positive focal lengths",
        ),
        (
            ["--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap"]
            + ["--matrix", "400", "400", "320", "248", "--balance", "0.5"],
            "--matrix states the view outright: leave out --balance and --fov-scale",
        ),
        (
            ["--role", "ego", "--source-size", FISHEYE_SOURCE, "--out", "t.icrmap"]
            + ["--matrix", "400", "400", "320", "248", "--fov-scale", "0.9"],
            "--matrix states the view outright: leave out --balance and --fov-scale",
        ),
    ],
)
def test_table_argument_errors_exit_2_before_anything_is_read_or_written(
    fisheye_station, tmp_path, monkeypatch, bad, said
):
    monkeypatch.chdir(tmp_path)
    code, printed, err = _main("table", "--calibration-dir", fisheye_station, *bad)
    assert code == 2 and printed == "" and "error: " in err and said in err
    assert [path.name for path in tmp_path.iterdir()] == ["calibration"]


def test_an_install_goes_under_the_ledger_kind_the_station_store_gives_the_role(take, tmp_path, monkeypatch):
    # The page installs under the same mapping, so a camera has one ledger entry whichever of the two installed it.
    monkeypatch.setitem(station_store.ROLE_KINDS, "wrist_left", "kind_of_the_store")
    calibration = tmp_path / "calibration"
    code, _, _ = _camera(
        take,
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        "Kim",
        role="wrist_left",
    )
    assert code == 0 and list(station_store.ledger(calibration)) == ["kind_of_the_store"]


@pytest.mark.parametrize(
    "typed", [" Alex  Kim ", "a\tb", "alex", "Kim\nLee", "k" * station_store.MAX_OPERATOR_LENGTH]
)
def test_the_ledger_records_an_operator_under_the_name_the_station_store_gives_what_was_typed(
    head_run, take, tmp_path, monkeypatch, typed
):
    # The solve itself is not what is looked at, so the shared run's result stands in for one.
    result = _graded_again(head_run, "intrinsic", {}, with_extrinsics=False)
    monkeypatch.setattr(cli, "run_camera_calibration", lambda *args, **options: result)
    calibration = tmp_path / "calibration"
    code, _, _ = _camera(
        take,
        "--mode",
        "intrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        typed,
    )
    assert code == 0
    # One person's takes and installs go under one name: the store's spelling, which the page's installs use too.
    assert station_store.ledger(calibration)["headset"]["operator"] == station_store.operator_name(typed)


def test_no_subcommand_is_an_argument_error():
    code, _, err = _main()
    assert code == 2 and "{camera,rectify,table}" in err


# --- the stream a lens was solved on ----------------------------------------------------------------------------

#: The synthetic take's picture as a camera bridge would publish it: received at twice the size, divided by 2.
RECEIVED = (2 * synthetic.SIZE[0], 2 * synthetic.SIZE[1])
STREAM = ["--stream-divisor", "2", "--stream-source-size", f"{RECEIVED[0]}x{RECEIVED[1]}"]


def _solved_once(head_run, monkeypatch):
    """Have the tool's solve answer with the shared run's intrinsics, since the solve is not what is looked at."""
    result = _graded_again(head_run, "intrinsic", {}, with_extrinsics=False)
    monkeypatch.setattr(cli, "run_camera_calibration", lambda *args, **options: result)
    return result


def test_an_install_with_the_stream_stated_writes_the_entry_the_pages_install_writes(
    head_run, take, tmp_path, monkeypatch
):
    _solved_once(head_run, monkeypatch)
    calibration = tmp_path / "calibration"
    code, out, _ = _camera(
        take,
        "--mode",
        "intrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        calibration,
        "--install",
        "--operator",
        "Kim",
        *STREAM,
    )
    assert code == 0
    said = (
        f"Stream: solved on the {RECEIVED[0]}x{RECEIVED[1]} picture the camera bridge receives, divided by 2; the "
        "calibration records that for rectification.\n"
    )
    assert said in out and out.index(said) < out.index("Review files:") < out.index("Installed:")
    installed = json.loads((calibration / HEAD_INTRINSICS).read_text())
    assert installed["stream"] == {"divisor": 2, "source_size_wh": list(RECEIVED)}
    # The page stamps a solve with what the launcher reported of the camera's stream: the same entry.
    reported = CameraStream(CAMERA, "head", "ego", RECEIVED, 2, synthetic.SIZE, None)
    assert installed["stream"] == StreamsState(cameras={CAMERA: reported}).stamp(CAMERA)
    # Which is what the launcher scales the lens by when it plans the camera's rectification.
    assert declared_divisor(load_intrinsics(calibration / HEAD_INTRINSICS)) == 2


def test_without_the_stream_options_the_installed_intrinsics_state_no_stream(head_run):
    installed = json.loads((head_run.calibration / HEAD_INTRINSICS).read_text())
    assert "stream" not in installed and "Stream:" not in head_run.out
    assert declared_divisor(load_intrinsics(head_run.calibration / HEAD_INTRINSICS)) == 1


def test_the_stream_is_said_and_nothing_is_installed_without_install(head_run, take, tmp_path, monkeypatch):
    result = _solved_once(head_run, monkeypatch)
    code, out, _ = _camera(
        take, "--mode", "intrinsic", "--out", tmp_path / "review", "--calibration-dir", tmp_path / "none", *STREAM
    )
    assert code == 0 and "Stream: solved on the" in out and "nstalled:" not in out
    assert result.intrinsics["stream"]["divisor"] == 2 and not (tmp_path / "none").exists()


@pytest.mark.parametrize(
    ("stated", "numbers"),
    [
        (
            ["--stream-divisor", "2", "--stream-source-size", "1920x1080"],
            "1920x1080 picture the camera bridge receives divided by 2",
        ),
        (["--stream-divisor", "1", "--stream-source-size", f"{RECEIVED[0]}x{RECEIVED[1]}"], "divided by 1"),
        (["--stream-divisor", "4", "--stream-source-size", f"{RECEIVED[0]}x{RECEIVED[1]}"], "divided by 4"),
    ],
)
def test_a_divisor_that_is_not_the_takes_picture_is_refused_before_the_solve_and_nothing_is_written(
    take, tmp_path, monkeypatch, stated, numbers
):
    asked = _stopped_at_the_solve(monkeypatch)
    before = synthetic.tree_snapshot(take.parent)
    code, out, err = _camera(
        take,
        "--mode",
        "intrinsic",
        "--out",
        tmp_path / "review",
        "--calibration-dir",
        tmp_path / "calibration",
        "--install",
        "--operator",
        "Kim",
        *stated,
    )
    width, height = synthetic.SIZE
    assert (code, out) == (1, "")
    assert err.startswith(f"not solved: the take's {width}x{height} picture is not the ") and numbers in err
    assert err.endswith(
        "give the stream's own --stream-divisor and --stream-source-size, or leave both out for a take that was "
        "not recorded from a divided stream\n"
    )
    # Refused before the solve was asked for anything, and before a folder was made for it.
    assert asked == {} and list(tmp_path.iterdir()) == []
    assert synthetic.tree_snapshot(take.parent) == before


@pytest.mark.parametrize(
    ("options", "said"),
    [
        (["--stream-divisor", "2"], "--stream-divisor and --stream-source-size are given together"),
        (["--stream-source-size", "1280x960"], "--stream-divisor and --stream-source-size are given together"),
        (
            ["--mode", "extrinsic", *STREAM],
            "--stream-divisor applies only when the intrinsics are solved, not with --mode extrinsic",
        ),
        (["--stream-divisor", "0", "--stream-source-size", "1280x960"], "is not a whole number of at least 1"),
        (["--stream-divisor", "2", "--stream-source-size", "1280"], "is not two whole numbers written like 14x9"),
    ],
)
def test_a_stream_that_is_half_stated_misplaced_or_malformed_is_an_argument_error(take, tmp_path, options, said):
    code, _, err = _camera(
        take, "--out", tmp_path / "review", "--calibration-dir", tmp_path / "calibration", *options
    )
    assert code == 2 and said in err
    assert list(tmp_path.iterdir()) == []


def test_the_help_of_the_camera_command_says_when_the_stream_options_are_needed():
    code, out, _ = _main("camera", "--help")
    said = " ".join(out.split())
    assert code == 0
    assert "--stream-divisor D" in said and "--stream-source-size WxH" in said
    assert (
        "Needed when the take was recorded from a bridged camera and the launcher is to rectify with these "
        "intrinsics: without the entry it takes them only for a picture of their own size and refuses to start "
        "on a divided one."
    ) in said
    assert "Refused when the take's picture is not this size divided by D" in said
    assert "--stream-divisor D --stream-source-size WxH" in " ".join(cli.__doc__.split())
