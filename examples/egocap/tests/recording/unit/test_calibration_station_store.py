# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import contextlib
import errno
import fcntl
import json
import logging
import os
import stat
import subprocess
import sys
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from egocap.calibration import files as calibration_files
from egocap.calibration import station_store
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    WRIST_OFFSETS,
    load_intrinsics,
)
from egocap.calibration.station_store import (
    CALIBRATION_FILES,
    HISTORY_DIR,
    LEDGER_NAME,
    StationStoreError,
    done_today,
    install,
    installed,
    ledger,
)
from egocap.recording.aligned_writer import ALIGNED_SESSION_SIDECARS

MORNING = datetime(2026, 3, 4, 9, 15, 7, tzinfo=timezone(timedelta(hours=-8)))
INTRINSICS = {
    "K": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
    "dist_coeffs": [-0.3, 0.1, 0.0, 0.0, -0.02],
    "image_size_wh": [640, 480],
    "rms_calibrate_camera": 0.21,
    "calibrated_at": "2026-03-04T09:14:00-08:00",
}
EXTRINSICS = {
    "T_headset_camera": np.eye(4).tolist(),
    "best_method": "first",
    "methods": {"first": {"board_position_std_norm_m": 0.004}, "second": {"board_position_std_norm_m": 0.009}},
}
OFFSETS = {"n_samples": 42, "calibrated_at": "2026-03-04T09:30:00-08:00"}
#: A whole number too large for a float.
HUGE = 10**400
#: Content that is not a JSON object a calibration file or the ledger could hold.
UNREADABLE = [
    "{not json",
    "[1, 2]",
    "",
    pytest.param("[" * 100_000, id="nested deeper than a reader follows"),
    pytest.param(b"\xff\xfe{}", id="bytes that are not UTF-8"),
    pytest.param('{"n": ' + "9" * 5000 + "}", id="a number too long to convert"),
]
#: Half of a surrogate pair: text that cannot be encoded for a page.
UNENCODABLE = "\ud83d"
#: An entry as an install the evening before left it in the ledger.
NIGHT_ENTRY = {
    "date": "2026-03-03",
    "at": "2026-03-03T21:00:00-08:00",
    "operator": "night shift",
    "files": [WRIST_OFFSETS],
}
#: Stands, in a ledger a test spells out, where ``NESTED`` goes.
TOO_DEEP = "<nested too deep>"
#: Lists nested deeper than the ledger's writer follows, and less deep than its reader gives up at.
NESTED = "[" * (2 * sys.getrecursionlimit()) + "]" * (2 * sys.getrecursionlimit())
#: The recorder's own list of the files it copies into a session lives in the backend.
BACKEND_APP = Path(__file__).resolve().parents[3] / "backend" / "egocap_web" / "app.py"
#: What another program installing into the same station at the same moment runs.
OTHER_PROGRAM = """
import sys
from pathlib import Path

from egocap.calibration.station_store import install

print("installing", flush=True)
install(Path(sys.argv[1]), "wrist_calibration_offsets.json", {"n_samples": 3}, kind="wrist", operator="other")
"""


def tree(directory):
    return sorted(str(path.relative_to(directory)) for path in directory.rglob("*"))


def by_name(directory):
    return {entry["name"]: entry for entry in installed(directory)}


def put(path, content):
    path.write_bytes(content if isinstance(content, bytes) else content.encode())


def nested_too_deep(content):
    # Put in as text: nothing that writes JSON here follows nesting this deep.
    return json.dumps(content).replace(json.dumps(TOO_DEEP), NESTED)


def archived(directory, name):
    # Every archived copy of the file, by its path under the history, with what it holds.
    history = directory / HISTORY_DIR
    return {str(path.relative_to(history)): path.read_bytes() for path in history.glob(f"*/*_{name}")}


def recorder_calibration_files(source):
    # Read from the backend's source, never imported: this suite tests the library without the web app.
    (assigned,) = [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and [ast.unparse(target) for target in node.targets] == ["_STATION_CALIBRATION_FILES"]
    ]
    # A name is spelled out, or is one of the library's constants however the module refers to it.
    return [
        element.value
        if isinstance(element, ast.Constant)
        else getattr(calibration_files, ast.unparse(element).rpartition(".")[2])
        for element in assigned.elts
    ]


# --- installing ------------------------------------------------------------------------------------------------


def test_a_calibration_is_installed_archived_and_noted_in_the_ledger(tmp_path):
    directory = tmp_path / "station" / "calibration"
    entry = install(directory, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)

    assert tree(directory) == [
        LEDGER_NAME,
        HEAD_INTRINSICS,
        HISTORY_DIR,
        f"{HISTORY_DIR}/2026-03-04",
        f"{HISTORY_DIR}/2026-03-04/091507_{HEAD_INTRINSICS}",
    ]
    # The live file is one a recorder can load, and the archive is the same content.
    assert load_intrinsics(directory / HEAD_INTRINSICS).record == INTRINSICS
    assert (
        json.loads((directory / HISTORY_DIR / "2026-03-04" / f"091507_{HEAD_INTRINSICS}").read_text())
        == INTRINSICS
    )
    assert entry == {
        "date": "2026-03-04",
        "at": "2026-03-04T09:15:07-08:00",
        "operator": "day shift",
        "files": [HEAD_INTRINSICS],
    }
    assert ledger(directory) == {"head_camera": entry}


def test_what_an_install_writes_has_the_permissions_of_any_new_file(tmp_path):
    # The launcher plans a correction from the lens file the page installed, and the two may run under
    # different accounts: a file made owner-only could not be read by the other.
    directory = tmp_path / "calibration"
    previous = os.umask(0o022)
    try:
        install(directory, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
        # A file installed over an earlier one is an ordinary file too, whatever the earlier one was.
        (directory / HEAD_INTRINSICS).chmod(0o600)
        (directory / LEDGER_NAME).chmod(0o600)
        evening = MORNING.replace(hour=18, minute=30, second=0)
        install(directory, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=evening)
        probe = directory / "probe"
        probe.write_text("")
        ordinary = stat.S_IMODE(probe.stat().st_mode)
        probe.unlink()
    finally:
        os.umask(previous)
    written = [path for path in directory.rglob("*") if path.is_file()]
    assert sorted(path.name for path in written) == sorted(
        [LEDGER_NAME, HEAD_INTRINSICS, f"091507_{HEAD_INTRINSICS}", f"183000_{HEAD_INTRINSICS}"]
    )
    assert ordinary == 0o644 and {stat.S_IMODE(path.stat().st_mode) for path in written} == {ordinary}


def test_installing_without_an_archive_keeps_no_history(tmp_path):
    install(
        tmp_path, WRIST_OFFSETS, OFFSETS, kind="wrist_offsets", operator="day shift", now=MORNING, archive=False
    )
    assert tree(tmp_path) == [LEDGER_NAME, WRIST_OFFSETS]


def test_each_install_keeps_its_own_dated_copy_so_an_earlier_calibration_can_be_recovered(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    later = MORNING + timedelta(days=2, hours=1)
    install(
        tmp_path,
        HEAD_INTRINSICS,
        {**INTRINSICS, "rms_calibrate_camera": 0.4},
        kind="head_camera",
        operator="night shift",
        now=later,
    )

    assert json.loads((tmp_path / HEAD_INTRINSICS).read_text())["rms_calibrate_camera"] == 0.4
    earlier = tmp_path / HISTORY_DIR / "2026-03-04" / f"091507_{HEAD_INTRINSICS}"
    assert json.loads(earlier.read_text())["rms_calibrate_camera"] == 0.21
    assert (tmp_path / HISTORY_DIR / "2026-03-06" / f"101507_{HEAD_INTRINSICS}").is_file()


def test_files_installed_under_one_kind_on_one_day_are_listed_together(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    second = MORNING + timedelta(minutes=20)
    entry = install(tmp_path, HEAD_EXTRINSICS, EXTRINSICS, kind="head_camera", operator="day shift", now=second)
    assert entry["files"] == [HEAD_INTRINSICS, HEAD_EXTRINSICS] and entry["at"] == "2026-03-04T09:35:07-08:00"

    # Installing one of them again moves it to the end and does not list it twice.
    third = MORNING + timedelta(minutes=40)
    again = install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=third)
    assert again["files"] == [HEAD_EXTRINSICS, HEAD_INTRINSICS]
    assert ledger(tmp_path) == {"head_camera": again}


def test_files_another_operator_installed_that_day_are_not_credited_to_the_one_installing_now(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="alex", now=MORNING)
    afternoon = MORNING + timedelta(hours=6)
    entry = install(tmp_path, HEAD_EXTRINSICS, EXTRINSICS, kind="headset", operator="blake", now=afternoon)
    assert entry == {
        "date": "2026-03-04",
        "at": "2026-03-04T15:15:07-08:00",
        "operator": "blake",
        "files": [HEAD_EXTRINSICS],
    }
    assert ledger(tmp_path) == {"headset": entry}


def test_an_operator_is_the_same_one_however_the_name_was_spaced_when_typed(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="day shift", now=MORNING)
    second = MORNING + timedelta(minutes=20)
    entry = install(tmp_path, HEAD_EXTRINSICS, EXTRINSICS, kind="headset", operator=" day  shift\n", now=second)
    assert entry["operator"] == "day shift" and entry["files"] == [HEAD_INTRINSICS, HEAD_EXTRINSICS]


def test_a_new_day_starts_the_kinds_list_again_and_other_kinds_are_left_alone(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    offsets = install(tmp_path, WRIST_OFFSETS, OFFSETS, kind="wrist_offsets", operator="night shift", now=MORNING)
    next_day = MORNING + timedelta(days=1)
    # The same operator as the day before: only the day can start the list again.
    entry = install(tmp_path, HEAD_EXTRINSICS, EXTRINSICS, kind="head_camera", operator="day shift", now=next_day)

    assert entry == {
        "date": "2026-03-05",
        "at": "2026-03-05T09:15:07-08:00",
        "operator": "day shift",
        "files": [HEAD_EXTRINSICS],
    }
    assert ledger(tmp_path) == {"head_camera": entry, "wrist_offsets": offsets}


def test_without_a_given_time_the_install_is_stamped_now_with_its_utc_offset(tmp_path):
    before = datetime.now().astimezone()
    entry = install(tmp_path, WRIST_OFFSETS, OFFSETS, kind="wrist_offsets", operator="day shift")
    stamped = datetime.fromisoformat(entry["at"])
    assert stamped.tzinfo is not None and timedelta(seconds=-1) <= stamped - before <= timedelta(minutes=1)
    assert entry["date"] == stamped.date().isoformat()
    assert (tmp_path / HISTORY_DIR / entry["date"]).is_dir()


@pytest.mark.parametrize(
    "name",
    [
        "notes.json",
        "../head_camera_intrinsics.json",
        "history/2026-03-04/091507_head_camera_intrinsics.json",
        "/tmp/head_camera_intrinsics.json",
        LEDGER_NAME,
        "",
        None,
        ["head_camera_intrinsics.json"],
    ],
)
def test_only_a_known_calibration_file_name_is_installed_and_the_name_sent_is_not_echoed(tmp_path, name):
    directory = tmp_path / "calibration"
    with pytest.raises(StationStoreError) as refused:
        install(directory, name, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    assert str(refused.value) == "that is not a calibration file a station keeps"
    assert tree(tmp_path) == []


@pytest.mark.parametrize("kind", ["", "Head Camera", "head-camera", "../x", "9lives", "k" * 41, None, 7])
def test_a_kind_that_is_not_a_short_lower_case_name_is_refused(tmp_path, kind):
    with pytest.raises(StationStoreError, match="a calibration kind is a short lower-case name"):
        install(
            tmp_path / "calibration", HEAD_INTRINSICS, INTRINSICS, kind=kind, operator="day shift", now=MORNING
        )
    assert tree(tmp_path) == []


@pytest.mark.parametrize("record", [[1, 2], "{}", None, 3.5])
def test_a_record_that_is_not_an_object_is_refused_by_file_name(tmp_path, record):
    with pytest.raises(StationStoreError) as refused:
        install(
            tmp_path / "calibration",
            HEAD_INTRINSICS,
            record,
            kind="head_camera",
            operator="day shift",
            now=MORNING,
        )
    assert str(refused.value) == f"{HEAD_INTRINSICS} must hold a JSON object"
    assert tree(tmp_path) == []


def test_a_record_that_cannot_be_written_as_json_leaves_the_live_file_and_the_ledger_as_they_were(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    before = {name: (tmp_path / name).read_text() for name in (HEAD_INTRINSICS, LEDGER_NAME)}
    with pytest.raises(TypeError):
        install(
            tmp_path, HEAD_INTRINSICS, {"K": np.eye(3)}, kind="head_camera", operator="night shift", now=MORNING
        )
    assert {name: (tmp_path / name).read_text() for name in before} == before
    assert not [path for path in tmp_path.rglob("*.tmp")]


@pytest.mark.parametrize(
    "typed, stored",
    [
        ("  day   shift ", "day shift"),
        ("day\nshift\t\x00\x1b[31m", "day shift [31m"),
        ("équipe du matin", "équipe du matin"),
        ("broken \ud800 surrogate", "broken surrogate"),
        ("x" * 500, "x" * station_store.MAX_OPERATOR_LENGTH),
        ("x" * 127 + " and more", "x" * 127),
        ("", ""),
        (None, ""),
        (17, ""),
    ],
)
def test_the_operator_typed_on_a_page_is_stored_printable_on_one_line_and_bounded(tmp_path, typed, stored):
    entry = install(tmp_path, WRIST_OFFSETS, OFFSETS, kind="wrist_offsets", operator=typed, now=MORNING)
    assert entry["operator"] == stored
    # What is stored is read back as it was written, and can be sent to a page as it is.
    assert ledger(tmp_path) == {"wrist_offsets": entry}
    assert json.dumps(ledger(tmp_path), ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize(
    ("typed", "name"),
    [
        ("Alex", "Alex"),
        ("  day   shift\n", "day_shift"),
        ("day\tshift\x1cB", "day_shift_B"),
        ("équipe du matin", "équipe_du_matin"),
        ("x" * station_store.MAX_OPERATOR_LENGTH, "x" * station_store.MAX_OPERATOR_LENGTH),
        ("x" * (station_store.MAX_OPERATOR_LENGTH + 1), None),
        ("", None),
        (" \t\n", None),
        ("al\x00ex", None),
        ("\x01", None),
        ("broken \ud800 surrogate", None),
        (None, None),
        (17, None),
        (["Alex"], None),
    ],
)
def test_an_operators_name_is_spelled_one_way_or_refused(typed, name):
    assert station_store.operator_name(typed) == name


@pytest.mark.parametrize("typed", ["Alex", " day  shift ", "x" * station_store.MAX_OPERATOR_LENGTH, "équipe"])
def test_a_name_the_rule_accepts_is_recorded_whole_exactly_as_the_rule_spells_it(tmp_path, typed):
    name = station_store.operator_name(typed)
    entry = install(tmp_path, WRIST_OFFSETS, OFFSETS, kind="wrist_offsets", operator=name, now=MORNING)
    assert entry["operator"] == name
    assert ledger(tmp_path)["wrist_offsets"]["operator"] == name


def test_an_install_is_stamped_once_it_holds_the_directory(tmp_path, monkeypatch):
    held = []

    class Clock(datetime):
        """A clock that notes whether the install's lock was held when the time was read."""

        @classmethod
        def now(cls, tz=None):
            held.append(station_store._INSTALL_LOCK.locked())
            return MORNING

    monkeypatch.setattr(station_store, "datetime", Clock)
    entry = install(tmp_path, WRIST_OFFSETS, OFFSETS, kind="wrist_offsets", operator="day_shift")

    # Stamped before it waited, an install could be archived as earlier than the one that went in ahead of it.
    assert held == [True]
    assert entry["date"] == "2026-03-04"


# --- run folders -----------------------------------------------------------------------------------------------


def test_a_run_folder_is_named_for_its_time_tool_and_role_under_the_runs_directory(tmp_path):
    # The name the review folders of existing stations carry for a camera solve.
    assert station_store.CAMERA_RUN_TOOL == "camera"
    out = station_store.run_directory(tmp_path, station_store.CAMERA_RUN_TOOL, "wrist_left", now=MORNING)
    assert out == tmp_path / station_store.RUNS_DIR / "20260304-091507_camera_wrist_left"
    # Naming a folder does not make it: a run that never starts leaves nothing behind.
    assert not out.exists() and not (tmp_path / station_store.RUNS_DIR).exists()


def test_two_runs_within_one_second_get_a_folder_each(tmp_path):
    first = station_store.run_directory(tmp_path, "camera", "ego", now=MORNING)
    first.mkdir(parents=True)
    second = station_store.run_directory(tmp_path, "camera", "ego", now=MORNING)
    second.mkdir()
    third = station_store.run_directory(tmp_path, "camera", "ego", now=MORNING)
    assert [second.name, third.name] == ["20260304-091507_camera_ego_2", "20260304-091507_camera_ego_3"]


def test_without_a_given_time_a_run_folder_is_named_for_now(tmp_path):
    before = datetime.now().replace(microsecond=0)
    out = station_store.run_directory(tmp_path, "camera", "ego")
    stamped = datetime.strptime(out.name.removesuffix("_camera_ego"), "%Y%m%d-%H%M%S")
    assert timedelta(0) <= stamped - before <= timedelta(minutes=1)


def test_every_camera_role_has_a_ledger_kind_the_store_accepts(tmp_path):
    assert set(station_store.ROLE_KINDS) == set(calibration_files.ROLE_INTRINSICS)
    for role, kind in station_store.ROLE_KINDS.items():
        name = calibration_files.ROLE_INTRINSICS[role]
        assert install(tmp_path, name, INTRINSICS, kind=kind, operator="day_shift", now=MORNING)["files"] == [name]


# --- the ledger ------------------------------------------------------------------------------------------------


def test_a_station_never_calibrated_has_an_empty_ledger(tmp_path):
    assert ledger(tmp_path) == {} and ledger(tmp_path / "absent") == {}


@pytest.mark.parametrize("content", UNREADABLE)
def test_an_unreadable_ledger_reads_as_empty_and_does_not_block_an_install(tmp_path, content):
    put(tmp_path / LEDGER_NAME, content)
    assert ledger(tmp_path) == {} and done_today(tmp_path, "head_camera", MORNING.date()) is False
    entry = install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    assert ledger(tmp_path) == {"head_camera": entry}


@pytest.mark.parametrize(
    "earlier",
    [
        "calibrated",
        {"date": "2026-03-04"},
        {"date": "2026-03-04", "files": "head_camera_intrinsics.json"},
        {"date": "2026-03-04", "files": ["../../secrets.json", ["nested"], 5]},
        # The same day and the same operator, so the list is carried over as far as it is known.
        {"date": "2026-03-04", "operator": "day shift"},
        {"date": "2026-03-04", "operator": "day shift", "files": "head_camera_intrinsics.json"},
        {"date": "2026-03-04", "operator": "day shift", "files": ["../../secrets.json", ["nested"], 5]},
        {"date": "2026-03-04", "operator": "day shift", "files": {"head_camera_intrinsics.json": True}},
    ],
)
def test_a_ledger_entry_edited_by_hand_carries_nothing_unknown_into_the_next_one(tmp_path, earlier):
    (tmp_path / LEDGER_NAME).write_text(json.dumps({"head_camera": earlier, "kept": {"as": "found"}}))
    entry = install(tmp_path, HEAD_EXTRINSICS, EXTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    assert entry["files"] == [HEAD_EXTRINSICS]
    # What else the file holds is written back as it was found, and read only as far as it is well formed.
    assert json.loads((tmp_path / LEDGER_NAME).read_text()) == {"head_camera": entry, "kept": {"as": "found"}}
    assert ledger(tmp_path) == {"head_camera": entry, "kept": {"files": []}}


@pytest.mark.parametrize(
    "by_hand, left_of_it",
    [
        pytest.param({"Kept By Hand": TOO_DEEP}, {}, id="under a key that is no kind"),
        pytest.param({"kept": TOO_DEEP}, {}, id="in the place of an entry"),
        pytest.param({"kept": {"note": TOO_DEEP}}, {"kept": {"files": []}}, id="inside an entry no install made"),
        pytest.param({"wrist": {**NIGHT_ENTRY, "note": TOO_DEEP}}, {}, id="inside an entry an install made"),
        pytest.param(
            {"wrist": {**NIGHT_ENTRY, "files": [WRIST_OFFSETS, TOO_DEEP]}}, {}, id="among the files of an entry"
        ),
    ],
)
def test_a_ledger_read_but_nested_too_deep_to_write_back_still_gets_the_entry_of_the_install(
    tmp_path, caplog, by_hand, left_of_it
):
    directory = tmp_path / "calibration"
    directory.mkdir()
    (directory / LEDGER_NAME).write_text(nested_too_deep({"wrist": NIGHT_ENTRY, **by_hand}))
    # The reader follows this ledger (one it could not read would read as empty) and the writer does not.
    assert ledger(directory)["wrist"] == NIGHT_ENTRY
    with pytest.raises(RecursionError):
        station_store.write_json(tmp_path / "probe.json", station_store.read_json_object(directory / LEDGER_NAME))

    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.station_store"):
        entry = install(directory, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="day shift", now=MORNING)

    assert entry == {
        "date": "2026-03-04",
        "at": "2026-03-04T09:15:07-08:00",
        "operator": "day shift",
        "files": [HEAD_INTRINSICS],
    }
    assert load_intrinsics(directory / HEAD_INTRINSICS).record == INTRINSICS
    # Every entry an install made is still there; what could not be written back is not.
    stored = json.loads((directory / LEDGER_NAME).read_text())
    assert stored == {"headset": entry, "wrist": NIGHT_ENTRY, **left_of_it}
    assert "nested too deep to write back whole" in caplog.text
    assert not list(tmp_path.rglob("*.tmp"))

    # What was written is a ledger like any other: the next install adds to it and has nothing to give up.
    caplog.clear()
    later = MORNING + timedelta(minutes=20)
    second = install(directory, HEAD_EXTRINSICS, EXTRINSICS, kind="headset", operator="day shift", now=later)
    assert second["files"] == [HEAD_INTRINSICS, HEAD_EXTRINSICS] and not caplog.records


def test_a_ledger_that_can_be_written_back_whole_is_and_nothing_is_said_about_it(tmp_path, caplog):
    by_hand = {"Kept By Hand": [[["as"], "found"]], "wrist": {**NIGHT_ENTRY, "note": {"by": ["hand"]}}}
    (tmp_path / LEDGER_NAME).write_text(json.dumps(by_hand))
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.station_store"):
        entry = install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="day shift", now=MORNING)
    assert json.loads((tmp_path / LEDGER_NAME).read_text()) == {**by_hand, "headset": entry}
    assert not caplog.records


def test_known_files_in_a_hand_edited_entry_of_the_same_day_and_operator_are_carried_over_once_each(tmp_path):
    earlier = {
        "date": "2026-03-04",
        "operator": "day shift",
        "files": [HEAD_INTRINSICS, "../../secrets.json", HEAD_EXTRINSICS, HEAD_INTRINSICS, WRIST_OFFSETS],
    }
    (tmp_path / LEDGER_NAME).write_text(json.dumps({"headset": earlier}))
    entry = install(tmp_path, HEAD_EXTRINSICS, EXTRINSICS, kind="headset", operator="day shift", now=MORNING)
    assert entry["files"] == [HEAD_INTRINSICS, WRIST_OFFSETS, HEAD_EXTRINSICS]


def test_a_ledger_edited_by_hand_is_read_only_as_far_as_this_store_could_have_written_it(tmp_path):
    by_hand = {
        "headset": {
            "date": "2026-03-04",
            "at": "2026-03-04T09:15:07-08:00\n",
            "operator": f"al{UNENCODABLE}ex " + "x" * 200,
            "note": f"by hand {UNENCODABLE}",
            "files": [HEAD_INTRINSICS, "../../secrets.json", HEAD_INTRINSICS, 5, ["nested"], UNENCODABLE],
        },
        "wrist": {"date": 20260304, "at": None, "operator": 7, "files": "all"},
        "wrist_left_camera": {"date": " ", "at": UNENCODABLE, "operator": "\n", "files": [LEFT_WRIST_INTRINSICS]},
        "stray": [1, 2],
        "Not A Kind": {"date": "2026-03-04"},
        "k" * 41: {"date": "2026-03-04"},
        UNENCODABLE: {"date": "2026-03-04"},
    }
    (tmp_path / LEDGER_NAME).write_text(json.dumps(by_hand))
    assert ledger(tmp_path) == {
        "headset": {
            "date": "2026-03-04",
            "at": "2026-03-04T09:15:07-08:00",
            "operator": ("al ex " + "x" * 200)[: station_store.MAX_OPERATOR_LENGTH],
            "files": [HEAD_INTRINSICS],
        },
        "wrist": {"files": []},
        # A day or a time with nothing in it is left out; a blank operator is how an unnamed install reads.
        "wrist_left_camera": {"operator": "", "files": [LEFT_WRIST_INTRINSICS]},
    }
    # Nothing a hand put there can make it impossible to send to a page.
    assert json.dumps(ledger(tmp_path), ensure_ascii=False).encode("utf-8")
    assert done_today(tmp_path, "headset", date(2026, 3, 4)) and not done_today(
        tmp_path, "wrist", date(2026, 3, 4)
    )


def test_done_today_is_true_only_for_that_kind_on_that_day(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    assert done_today(tmp_path, "head_camera", date(2026, 3, 4)) is True
    assert done_today(tmp_path, "head_camera", MORNING + timedelta(hours=5)) is True
    assert done_today(tmp_path, "head_camera", date(2026, 3, 5)) is False
    assert done_today(tmp_path, "wrist_offsets", date(2026, 3, 4)) is False
    assert done_today(tmp_path / "absent", "head_camera", date(2026, 3, 4)) is False


def test_done_today_reads_a_damaged_entry_as_not_done(tmp_path):
    (tmp_path / LEDGER_NAME).write_text(json.dumps({"head_camera": "2026-03-04"}))
    assert done_today(tmp_path, "head_camera", date(2026, 3, 4)) is False


# --- what is installed -----------------------------------------------------------------------------------------


def test_every_known_file_is_listed_in_a_fixed_order_and_an_empty_station_has_none_present(tmp_path):
    assert CALIBRATION_FILES == (
        HEAD_INTRINSICS,
        HEAD_EXTRINSICS,
        LEFT_WRIST_INTRINSICS,
        RIGHT_WRIST_INTRINSICS,
        WRIST_OFFSETS,
    )
    expected = [{"name": name, "present": False} for name in CALIBRATION_FILES]
    assert installed(tmp_path) == expected and installed(tmp_path / "absent") == expected


def test_each_installed_file_reports_when_it_was_made_and_its_headline_quality(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    install(
        tmp_path,
        HEAD_EXTRINSICS,
        {**EXTRINSICS, "calibrated_at": "2026-03-04T09:20:00-08:00"},
        kind="head_camera",
        operator="day shift",
        now=MORNING,
    )
    install(
        tmp_path,
        RIGHT_WRIST_INTRINSICS,
        {**INTRINSICS, "rms_calibrate_camera": 0.33},
        kind="wrist_cameras",
        operator="day shift",
        now=MORNING,
    )
    install(tmp_path, WRIST_OFFSETS, OFFSETS, kind="wrist_offsets", operator="day shift", now=MORNING)

    assert installed(tmp_path) == [
        {
            "name": HEAD_INTRINSICS,
            "present": True,
            "readable": True,
            "calibrated_at": "2026-03-04T09:14:00-08:00",
            "rms_calibrate_camera": 0.21,
        },
        {
            "name": HEAD_EXTRINSICS,
            "present": True,
            "readable": True,
            "calibrated_at": "2026-03-04T09:20:00-08:00",
            "board_position_std_norm_m": 0.004,
        },
        {"name": LEFT_WRIST_INTRINSICS, "present": False},
        {
            "name": RIGHT_WRIST_INTRINSICS,
            "present": True,
            "readable": True,
            "calibrated_at": "2026-03-04T09:14:00-08:00",
            "rms_calibrate_camera": 0.33,
        },
        {
            "name": WRIST_OFFSETS,
            "present": True,
            "readable": True,
            "calibrated_at": "2026-03-04T09:30:00-08:00",
            "n_samples": 42,
        },
    ]


@pytest.mark.parametrize("stated", [None, "", 20260304, UNENCODABLE, " \n\t\x00"])
def test_a_file_that_does_not_say_when_it_was_made_reports_when_it_was_last_written(tmp_path, stated):
    record = {key: value for key, value in INTRINSICS.items() if key != "calibrated_at"}
    if stated is not None:
        record["calibrated_at"] = stated
    path = tmp_path / HEAD_INTRINSICS
    path.write_text(json.dumps(record))
    written = datetime(2026, 2, 1, 12, 0, 0).timestamp()
    os.utime(path, (written, written))

    reported = datetime.fromisoformat(by_name(tmp_path)[HEAD_INTRINSICS]["calibrated_at"])
    assert reported.tzinfo is not None and reported.timestamp() == written


@pytest.mark.parametrize(
    "stated, shown",
    [
        ("2026-03-04T09:14:00-08:00\n", "2026-03-04T09:14:00-08:00"),
        (f"{UNENCODABLE}2026-03-04\t09:14", "2026-03-04 09:14"),
        pytest.param("x" * 500, "x" * 80, id="longer than a line"),
    ],
)
def test_when_a_file_says_it_was_made_is_shown_as_one_printable_bounded_line(tmp_path, stated, shown):
    (tmp_path / WRIST_OFFSETS).write_text(json.dumps({"n_samples": 3, "calibrated_at": stated}))
    assert by_name(tmp_path)[WRIST_OFFSETS]["calibrated_at"] == shown
    # A page is sent the listing as it is.
    assert json.dumps(installed(tmp_path), ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize(
    "name, record",
    [
        (HEAD_INTRINSICS, {}),
        (HEAD_INTRINSICS, {"rms_calibrate_camera": "0.2"}),
        (LEFT_WRIST_INTRINSICS, {"rms_calibrate_camera": True}),
        (RIGHT_WRIST_INTRINSICS, {"rms_calibrate_camera": float("nan")}),
        (HEAD_EXTRINSICS, {}),
        (HEAD_EXTRINSICS, {"best_method": "first"}),
        (HEAD_EXTRINSICS, {"best_method": "first", "methods": ["first"]}),
        (HEAD_EXTRINSICS, {"best_method": "first", "methods": {"second": {"board_position_std_norm_m": 0.01}}}),
        (HEAD_EXTRINSICS, {"best_method": "first", "methods": {"first": 0.004}}),
        (HEAD_EXTRINSICS, {"best_method": "first", "methods": {"first": {}}}),
        (HEAD_EXTRINSICS, {"best_method": ["first"], "methods": {"first": {"board_position_std_norm_m": 0.004}}}),
        (WRIST_OFFSETS, {}),
        (WRIST_OFFSETS, {"n_samples": "many"}),
        (WRIST_OFFSETS, {"n_samples": HUGE}),
        (LEFT_WRIST_INTRINSICS, {"rms_calibrate_camera": HUGE}),
        (HEAD_EXTRINSICS, {"best_method": "first", "methods": {"first": {"board_position_std_norm_m": -HUGE}}}),
    ],
)
def test_a_file_whose_record_has_no_usable_quality_number_is_listed_without_one(tmp_path, name, record):
    (tmp_path / name).write_text(json.dumps({**record, "calibrated_at": "2026-03-04T09:14:00-08:00"}))
    assert by_name(tmp_path)[name] == {
        "name": name,
        "present": True,
        "readable": True,
        "calibrated_at": "2026-03-04T09:14:00-08:00",
    }


@pytest.mark.parametrize("content", UNREADABLE)
def test_an_unreadable_file_is_reported_as_present_and_unreadable_never_raised(tmp_path, content):
    put(tmp_path / HEAD_EXTRINSICS, content)
    assert by_name(tmp_path)[HEAD_EXTRINSICS] == {"name": HEAD_EXTRINSICS, "present": True, "readable": False}


def test_a_directory_in_the_place_of_a_file_is_reported_as_unreadable(tmp_path):
    (tmp_path / WRIST_OFFSETS).mkdir()
    assert by_name(tmp_path)[WRIST_OFFSETS] == {"name": WRIST_OFFSETS, "present": True, "readable": False}


def test_a_file_that_vanishes_between_being_read_and_being_dated_is_reported_as_unreadable(tmp_path, monkeypatch):
    path = tmp_path / HEAD_INTRINSICS
    path.write_text(json.dumps(INTRINSICS))

    def read_then_lose(target):
        record = json.loads(target.read_text())
        target.unlink()
        return record

    monkeypatch.setattr(station_store, "read_json_object", read_then_lose)
    assert by_name(tmp_path)[HEAD_INTRINSICS] == {"name": HEAD_INTRINSICS, "present": True, "readable": False}


# --- what an install replaces ----------------------------------------------------------------------------------


def test_a_file_the_store_did_not_archive_is_kept_before_it_is_replaced(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    by_hand = '{"K": "placed by hand"}'
    (tmp_path / HEAD_INTRINSICS).write_text(by_hand)
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    day = tmp_path / HISTORY_DIR / "2026-03-04"
    assert sorted(path.name for path in day.iterdir()) == [
        f"091507_{HEAD_INTRINSICS}",
        f"091507_replaced_{HEAD_INTRINSICS}",
    ]
    assert (day / f"091507_replaced_{HEAD_INTRINSICS}").read_text() == by_hand


def test_a_file_the_store_installed_is_not_archived_a_second_time_when_replaced(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    later = MORNING + timedelta(hours=1)
    install(
        tmp_path,
        HEAD_INTRINSICS,
        {**INTRINSICS, "rms_calibrate_camera": 0.3},
        kind="head_camera",
        operator="x",
        now=later,
    )
    names = sorted(path.name for path in (tmp_path / HISTORY_DIR / "2026-03-04").iterdir())
    assert names == [f"091507_{HEAD_INTRINSICS}", f"101507_{HEAD_INTRINSICS}"]


def test_history_that_cannot_be_read_does_not_stand_in_for_a_copy(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="head_camera", operator="day shift", now=MORNING)
    # The newest "copy" is a directory: it cannot vouch that the installed file is archived.
    (tmp_path / HISTORY_DIR / "2026-03-05").mkdir()
    (tmp_path / HISTORY_DIR / "2026-03-05" / f"080000_{HEAD_INTRINSICS}").mkdir()
    later = MORNING + timedelta(days=2)
    install(
        tmp_path,
        HEAD_INTRINSICS,
        {**INTRINSICS, "rms_calibrate_camera": 0.3},
        kind="head_camera",
        operator="x",
        now=later,
    )
    kept = tmp_path / HISTORY_DIR / "2026-03-06" / f"091507_replaced_{HEAD_INTRINSICS}"
    assert json.loads(kept.read_text()) == INTRINSICS


@pytest.mark.parametrize("name", CALIBRATION_FILES)
def test_a_file_placed_by_hand_is_kept_once_however_many_installs_follow_it(tmp_path, name):
    by_hand = b'{"placed": "by hand"}'
    (tmp_path / name).write_bytes(by_hand)
    # Twice within one second, later the same day, and on a later day.
    moments = [MORNING, MORNING, MORNING + timedelta(minutes=10), MORNING + timedelta(days=1)]
    for turn, moment in enumerate(moments):
        install(tmp_path, name, {"turn": turn}, kind="headset", operator="day shift", now=moment)

    copies = archived(tmp_path, name)
    assert set(copies) == {
        f"2026-03-04/091507_replaced_{name}",
        f"2026-03-04/091507_{name}",
        f"2026-03-04/091507-2_{name}",
        f"2026-03-04/092507_{name}",
        f"2026-03-05/091507_{name}",
    }
    # The one kept copy is the hand-placed file, and each install still has its own.
    assert copies[f"2026-03-04/091507_replaced_{name}"] == by_hand
    assert json.loads(copies[f"2026-03-04/091507_{name}"]) == {"turn": 0}
    assert json.loads(copies[f"2026-03-04/091507-2_{name}"]) == {"turn": 1}
    assert json.loads((tmp_path / name).read_text()) == {"turn": 3}


def test_a_file_placed_by_hand_between_two_installs_in_one_second_is_kept_beside_the_first_ones_copies(tmp_path):
    first, second = b'{"placed": "first"}', b'{"placed": "second"}'
    (tmp_path / WRIST_OFFSETS).write_bytes(first)
    install(tmp_path, WRIST_OFFSETS, {"turn": 0}, kind="wrist", operator="day shift", now=MORNING)
    (tmp_path / WRIST_OFFSETS).write_bytes(second)
    install(tmp_path, WRIST_OFFSETS, {"turn": 1}, kind="wrist", operator="day shift", now=MORNING)
    # The newest copy is the second install's, so a later install has nothing more to keep.
    install(
        tmp_path, WRIST_OFFSETS, {"turn": 2}, kind="wrist", operator="day shift", now=MORNING + timedelta(hours=1)
    )

    copies = archived(tmp_path, WRIST_OFFSETS)
    assert set(copies) == {
        f"2026-03-04/091507_replaced_{WRIST_OFFSETS}",
        f"2026-03-04/091507_{WRIST_OFFSETS}",
        f"2026-03-04/091507-2_replaced_{WRIST_OFFSETS}",
        f"2026-03-04/091507-2_{WRIST_OFFSETS}",
        f"2026-03-04/101507_{WRIST_OFFSETS}",
    }
    assert copies[f"2026-03-04/091507_replaced_{WRIST_OFFSETS}"] == first
    assert copies[f"2026-03-04/091507-2_replaced_{WRIST_OFFSETS}"] == second
    assert json.loads(copies[f"2026-03-04/091507_{WRIST_OFFSETS}"]) == {"turn": 0}


def test_many_installs_within_one_second_are_still_told_apart_in_the_order_they_were_made(tmp_path):
    for turn in range(11):
        install(tmp_path, HEAD_EXTRINSICS, {"turn": turn}, kind="headset", operator="day shift", now=MORNING)
    install(
        tmp_path,
        HEAD_EXTRINSICS,
        EXTRINSICS,
        kind="headset",
        operator="day shift",
        now=MORNING + timedelta(hours=1),
    )

    copies = archived(tmp_path, HEAD_EXTRINSICS)
    assert json.loads(copies[f"2026-03-04/091507-11_{HEAD_EXTRINSICS}"]) == {"turn": 10}
    # The eleventh is the newest of that second, not the one whose name sorts last: nothing is kept again.
    assert len(copies) == 12 and not [path for path in copies if "_replaced_" in path]


def test_a_copy_kept_by_an_install_that_then_failed_is_not_kept_a_second_time(tmp_path):
    by_hand = b'{"placed": "by hand"}'
    (tmp_path / HEAD_INTRINSICS).write_bytes(by_hand)
    with pytest.raises(TypeError):
        install(tmp_path, HEAD_INTRINSICS, {"K": np.eye(3)}, kind="headset", operator="day shift", now=MORNING)
    assert (tmp_path / HEAD_INTRINSICS).read_bytes() == by_hand

    # The failed install let go of the station, and the copy it kept still vouches for the live file.
    later = MORNING + timedelta(hours=1)
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="day shift", now=later)
    assert set(archived(tmp_path, HEAD_INTRINSICS)) == {
        f"2026-03-04/091507_replaced_{HEAD_INTRINSICS}",
        f"2026-03-04/101507_{HEAD_INTRINSICS}",
    }


def test_a_copy_dropped_into_the_history_by_hand_costs_an_extra_kept_copy_and_never_an_install(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="day shift", now=MORNING)
    # Its name is no stamp, and it sorts after every stamp of the day.
    (tmp_path / HISTORY_DIR / "2026-03-04" / f"notes-final_{HEAD_INTRINSICS}").write_text("{}")
    later = MORNING + timedelta(hours=1)
    install(
        tmp_path,
        HEAD_INTRINSICS,
        {**INTRINSICS, "rms_calibrate_camera": 0.3},
        kind="headset",
        operator="day shift",
        now=later,
    )
    kept = tmp_path / HISTORY_DIR / "2026-03-04" / f"101507_replaced_{HEAD_INTRINSICS}"
    assert json.loads(kept.read_text()) == INTRINSICS


def test_the_kept_copy_of_a_replaced_file_is_on_disk_before_the_file_is_replaced(tmp_path, monkeypatch):
    by_hand = b'{"placed": "by hand"}'
    live = tmp_path / HEAD_INTRINSICS
    live.write_bytes(by_hand)
    synced, fsync = [], os.fsync

    def noting(descriptor):
        # Which file or directory, how much of it was written by then, and what was live at that moment.
        status = os.fstat(descriptor)
        synced.append((status.st_ino, status.st_size, live.read_bytes()))
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", noting)
    install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="day shift", now=MORNING)

    kept = tmp_path / HISTORY_DIR / "2026-03-04" / f"091507_replaced_{HEAD_INTRINSICS}"
    assert kept.read_bytes() == by_hand
    # Its content is synced whole while the hand-placed file is still the live one ...
    copy = (kept.stat().st_ino, len(by_hand), by_hand)
    assert copy in synced
    # ... and so, after it, is the directory entry that names it.
    after = [(inode, live_then) for inode, _, live_then in synced[synced.index(copy) + 1 :]]
    assert (kept.parent.stat().st_ino, by_hand) in after


# --- one install at a time -------------------------------------------------------------------------------------


def test_an_install_from_another_program_at_the_same_moment_loses_neither_ledger_entry(tmp_path, monkeypatch):
    write, others = station_store.write_json, []

    def overlapped(path, data):
        # The other program starts its install while this one is between reading the ledger and writing it,
        # and is given the time to finish that it would use if nothing held it back.
        if path.name == LEDGER_NAME:
            other = subprocess.Popen([sys.executable, "-c", OTHER_PROGRAM, str(tmp_path)], stdout=subprocess.PIPE)
            others.append(other)
            assert other.stdout.readline() == b"installing\n"
            with contextlib.suppress(subprocess.TimeoutExpired):
                other.wait(timeout=1.0)
        write(path, data)

    monkeypatch.setattr(station_store, "write_json", overlapped)
    try:
        install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="page", now=MORNING)
        (other,) = others
        assert other.wait(timeout=60) == 0
    finally:
        for other in others:
            other.kill()
            other.stdout.close()
    assert sorted(ledger(tmp_path)) == ["headset", "wrist"]
    assert [entry["name"] for entry in installed(tmp_path) if entry["present"]] == [HEAD_INTRINSICS, WRIST_OFFSETS]


def test_where_a_directory_cannot_be_locked_an_install_still_goes_in_and_threads_still_take_turns(
    tmp_path, monkeypatch, caplog
):
    def unsupported(descriptor, operation):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", unsupported)
    write, others = station_store.write_json, []

    def overlapped(path, data):
        # A second thread starts its install while the first is between reading the ledger and writing it.
        if path.name == LEDGER_NAME and not others:
            other = threading.Thread(
                target=install,
                args=(tmp_path, WRIST_OFFSETS, OFFSETS),
                kwargs={"kind": "wrist", "operator": "night shift", "now": MORNING},
            )
            others.append(other)
            other.start()
            other.join(timeout=0.5)
        write(path, data)

    monkeypatch.setattr(station_store, "write_json", overlapped)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.station_store"):
        install(tmp_path, HEAD_INTRINSICS, INTRINSICS, kind="headset", operator="day shift", now=MORNING)
    (other,) = others
    other.join(timeout=60)
    assert not other.is_alive()
    assert sorted(ledger(tmp_path)) == ["headset", "wrist"]
    assert "could not be locked" in caplog.text


# --- the same names everywhere ---------------------------------------------------------------------------------


def test_the_recorder_copies_into_a_session_exactly_the_files_the_store_installs():
    assert sorted(recorder_calibration_files(BACKEND_APP.read_text())) == sorted(CALIBRATION_FILES)


def test_the_recorders_list_is_read_whether_a_name_is_spelled_out_or_is_one_of_the_librarys_constants():
    source = '_STATION_CALIBRATION_FILES = ("sixth.json", HEAD_INTRINSICS, files.WRIST_OFFSETS)\nOTHER = ("x",)'
    assert recorder_calibration_files(source) == ["sixth.json", HEAD_INTRINSICS, WRIST_OFFSETS]


def test_every_file_the_store_installs_is_carried_into_an_aligned_copy_of_a_session():
    assert set(CALIBRATION_FILES) <= set(ALIGNED_SESSION_SIDECARS)
