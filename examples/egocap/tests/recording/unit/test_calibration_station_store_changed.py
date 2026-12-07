# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# An install that changes a part of the installed file: what it is handed, what it writes, and that the
# directory is held from the read to the write.

import json
from datetime import datetime, timedelta, timezone

import pytest

from egocap.calibration import provenance, station_store
from egocap.calibration.files import CAMERA_LATENCY
from egocap.calibration.station_store import HISTORY_DIR, StationStoreError, install, install_changed

NOON = datetime(2026, 3, 4, 12, 0, 0, tzinfo=timezone(timedelta(hours=-8)))
KIND = station_store.CAMERA_LATENCY_KIND


def changed(directory, change, now=NOON):
    return install_changed(directory, CAMERA_LATENCY, change, kind=KIND, operator="Alex", now=now)


def test_with_nothing_installed_the_change_is_handed_nothing_and_what_it_answers_is_installed(tmp_path):
    handed = []
    entry = changed(tmp_path / "calibration", lambda current: handed.append(current) or {"roles": {"ego": 1}})
    assert handed == [None] and entry["files"] == [CAMERA_LATENCY] and entry["operator"] == "Alex"
    written = json.loads((tmp_path / "calibration" / CAMERA_LATENCY).read_text())
    assert provenance.without_validity(written) == {"roles": {"ego": 1}}
    assert written["provenance"]["validity"] == {"valid_from": NOON.isoformat(), "supersedes": None}


def test_the_change_is_handed_the_installed_record_without_what_its_install_added_and_the_old_file_is_kept(
    tmp_path,
):
    install(tmp_path, CAMERA_LATENCY, {"roles": {"ego": 1}}, kind=KIND, operator="Alex", now=NOON)
    before = (tmp_path / CAMERA_LATENCY).read_bytes()
    handed = []

    def add_a_role(current):
        handed.append(current)
        return {"roles": {**current["roles"], "wrist_left": 2}}

    changed(tmp_path, add_a_role, NOON + timedelta(minutes=5))
    assert handed == [{"roles": {"ego": 1}}]
    written = json.loads((tmp_path / CAMERA_LATENCY).read_text())
    assert written["roles"] == {"ego": 1, "wrist_left": 2}
    assert written["provenance"]["validity"]["supersedes"]["sha256"]
    assert before in [path.read_bytes() for path in (tmp_path / HISTORY_DIR / "2026-03-04").iterdir()]


@pytest.mark.parametrize("content", ["{not json", "[1, 2]"])
def test_an_installed_file_that_is_no_json_object_is_handed_over_as_nothing(tmp_path, content):
    (tmp_path / CAMERA_LATENCY).write_text(content)
    handed = []
    changed(tmp_path, lambda current: handed.append(current) or {"roles": {}})
    assert handed == [None]


def test_the_directory_is_held_while_the_change_decides(tmp_path):
    held = []
    changed(tmp_path, lambda current: held.append(station_store._INSTALL_LOCK.locked()) or {"roles": {}})
    assert held == [True] and not station_store._INSTALL_LOCK.locked()


def test_a_change_that_refuses_leaves_everything_as_it_was(tmp_path):
    install(tmp_path, CAMERA_LATENCY, {"roles": {"ego": 1}}, kind=KIND, operator="Alex", now=NOON)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    def refuse(current):
        raise StationStoreError("not this one")

    with pytest.raises(StationStoreError, match="not this one"):
        changed(tmp_path, refuse)
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert not station_store._INSTALL_LOCK.locked()


def test_a_change_that_answers_no_json_object_is_refused(tmp_path):
    with pytest.raises(StationStoreError, match="camera_latency.json must hold a JSON object"):
        changed(tmp_path, lambda current: [1])
    assert not (tmp_path / CAMERA_LATENCY).exists()


def test_a_change_that_answers_the_record_already_installed_writes_no_file(tmp_path):
    install(tmp_path, CAMERA_LATENCY, {"roles": {"ego": 1}}, kind=KIND, operator="Alex", now=NOON)
    before = (tmp_path / CAMERA_LATENCY).read_bytes()
    entry = changed(tmp_path, lambda current: current, NOON + timedelta(minutes=5))
    assert entry["unchanged"] == [CAMERA_LATENCY] and (tmp_path / CAMERA_LATENCY).read_bytes() == before


def test_a_name_or_a_kind_an_install_would_not_take_is_refused_before_the_change_is_asked(tmp_path):
    asked = []
    with pytest.raises(StationStoreError, match="not a calibration file a station keeps"):
        install_changed(tmp_path, "other.json", asked.append, kind=KIND, operator="Alex")
    with pytest.raises(StationStoreError, match="a short lower-case name"):
        install_changed(tmp_path, CAMERA_LATENCY, asked.append, kind="Not A Kind", operator="Alex")
    assert asked == [] and not list(tmp_path.iterdir())


def test_nothing_is_changed_while_a_move_of_lens_files_is_not_finished(tmp_path):
    (tmp_path / station_store.ROLE_CHANGE_JOURNAL).write_text("{}")
    asked = []
    with pytest.raises(StationStoreError) as refused:
        changed(tmp_path, asked.append)
    assert str(refused.value) == station_store.INSTALL_HELD and asked == []
