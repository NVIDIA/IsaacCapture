# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Keeping a calibration file in the history before something other than an install removes or rewrites it, and
the camera a record is stamped for."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime

import pytest

from egocap.calibration import station_store
from egocap.calibration.files import (
    HEAD_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    CalibrationFileError,
    camera_stamp,
    camera_stamp_note,
    other_camera_problem,
    read_json_object_with_sha256,
)
from egocap.calibration.station_store import HISTORY_DIR, StationStoreError, holding, install, keep_copy

NOON = datetime(2026, 3, 4, 12, 0, 0)


def _history(directory):
    return sorted(
        str(path.relative_to(directory / HISTORY_DIR)) for path in (directory / HISTORY_DIR).rglob("*.json")
    )


def test_a_file_the_history_does_not_hold_is_kept_as_an_install_keeps_a_replaced_one(tmp_path):
    (tmp_path / LEFT_WRIST_INTRINSICS).write_text('{"camera": "cam_b"}')
    kept = keep_copy(tmp_path, LEFT_WRIST_INTRINSICS, NOON)
    assert kept == tmp_path / HISTORY_DIR / "2026-03-04" / f"120000_replaced_{LEFT_WRIST_INTRINSICS}"
    assert kept.read_text() == '{"camera": "cam_b"}'
    # The live file is the caller's to remove: it is still there.
    assert (tmp_path / LEFT_WRIST_INTRINSICS).read_text() == '{"camera": "cam_b"}'


def test_a_file_the_history_already_holds_as_its_newest_copy_is_not_kept_twice(tmp_path):
    install(tmp_path, HEAD_INTRINSICS, {"rms_calibrate_camera": 0.2}, kind="headset", operator="Alex", now=NOON)
    before = _history(tmp_path)
    assert keep_copy(tmp_path, HEAD_INTRINSICS, NOON) is None
    assert _history(tmp_path) == before


def test_two_kept_in_one_second_do_not_overwrite_each_other(tmp_path):
    (tmp_path / HEAD_INTRINSICS).write_text('{"n": 1}')
    first = keep_copy(tmp_path, HEAD_INTRINSICS, NOON)
    (tmp_path / HEAD_INTRINSICS).write_text('{"n": 2}')
    second = keep_copy(tmp_path, HEAD_INTRINSICS, NOON)
    assert first != second and second.name == f"120000-2_replaced_{HEAD_INTRINSICS}"
    assert (first.read_text(), second.read_text()) == ('{"n": 1}', '{"n": 2}')


def test_the_moment_is_now_when_none_is_given(tmp_path):
    (tmp_path / HEAD_INTRINSICS).write_text("{}")
    kept = keep_copy(tmp_path, HEAD_INTRINSICS)
    assert kept.parent.name == datetime.now().astimezone().strftime("%Y-%m-%d")


def test_a_file_that_cannot_be_read_or_kept_is_an_error_and_not_a_silent_nothing(tmp_path):
    with pytest.raises(OSError):
        keep_copy(tmp_path, HEAD_INTRINSICS, NOON)
    (tmp_path / HEAD_INTRINSICS).write_text("{}")
    # A file where the history's folder should be: no copy can be written.
    (tmp_path / HISTORY_DIR).write_text("")
    with pytest.raises(OSError):
        keep_copy(tmp_path, HEAD_INTRINSICS, NOON)
    assert (tmp_path / HEAD_INTRINSICS).read_text() == "{}"


def test_only_a_stations_own_file_names_are_kept(tmp_path):
    (tmp_path / "other.json").write_text("{}")
    with pytest.raises(StationStoreError, match="not a calibration file a station keeps"):
        keep_copy(tmp_path, "other.json", NOON)
    with pytest.raises(StationStoreError):
        keep_copy(tmp_path, "../other.json", NOON)


def test_a_held_directory_makes_an_install_wait_its_turn(tmp_path):
    order: list[str] = []

    def installing() -> None:
        install(tmp_path, HEAD_INTRINSICS, {"n": 1}, kind="headset", operator="Alex", now=NOON)
        order.append("installed")

    with holding(tmp_path):
        other = threading.Thread(target=installing)
        other.start()
        other.join(timeout=0.2)
        assert other.is_alive() and order == []
        order.append("released")
    other.join(timeout=10)
    assert order == ["released", "installed"]


def test_nothing_is_installed_while_a_move_of_lens_files_is_not_finished(tmp_path):
    (tmp_path / HEAD_INTRINSICS).write_text('{"n": 0}')
    (tmp_path / station_store.ROLE_CHANGE_JOURNAL).write_text("{}")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    for name in station_store.CALIBRATION_FILES:
        with pytest.raises(StationStoreError) as refused:
            install(tmp_path, name, {"n": 1}, kind="headset", operator="Alex", now=NOON)
        assert str(refused.value) == station_store.INSTALL_HELD
    assert (
        "role_change_journal.json" in station_store.INSTALL_HELD
        and "Start the backend" in station_store.INSTALL_HELD
    )
    # No file, no history and no ledger entry: the move ends against the bytes it found.
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    (tmp_path / station_store.ROLE_CHANGE_JOURNAL).unlink()
    install(tmp_path, HEAD_INTRINSICS, {"n": 1}, kind="headset", operator="Alex", now=NOON)
    assert json.loads((tmp_path / HEAD_INTRINSICS).read_text())["n"] == 1


def test_a_camera_stamp_is_what_the_checks_of_a_roles_camera_read(tmp_path):
    record = {"K": [], **camera_stamp("cam_b")}
    assert json.loads(json.dumps(record))["camera"] == "cam_b"
    assert camera_stamp_note(record, LEFT_WRIST_INTRINSICS) is None
    assert other_camera_problem(record, "cam_b", LEFT_WRIST_INTRINSICS) is None
    assert other_camera_problem(record, "cam_c", LEFT_WRIST_INTRINSICS) is not None
    assert station_store.CALIBRATION_FILES  # the names kept are the station's own


def test_a_files_object_and_the_hash_of_its_bytes_come_from_one_read(tmp_path):
    path = tmp_path / HEAD_INTRINSICS
    path.write_bytes(b'{"camera":  "cam_a"}')
    record, digest = read_json_object_with_sha256(path)
    assert record == {"camera": "cam_a"} and digest == hashlib.sha256(b'{"camera":  "cam_a"}').hexdigest()
    path.write_text("[1]")
    with pytest.raises(CalibrationFileError, match="head_camera_intrinsics.json does not hold a JSON object"):
        read_json_object_with_sha256(path)
    with pytest.raises(CalibrationFileError, match="left_wrist_camera_intrinsics.json could not be read"):
        read_json_object_with_sha256(tmp_path / LEFT_WRIST_INTRINSICS)
