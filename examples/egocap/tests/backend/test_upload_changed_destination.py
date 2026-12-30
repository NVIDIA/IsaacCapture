# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a changed destination does to a take that is part-way: nothing sent to one place counts for another.

A take's files already sent, and the files beside a batch's takes, are recorded for the destination they were
sent to. When the bucket, a folder or the storage is changed while a take is part-way, the take goes to the new
place whole before it is recorded as uploaded there. A take that was uploaded whole before the change is not
sent again: one station has one destination, and a corrected destination resends nothing that is finished.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egocap_web.upload_ledger import LEDGER_DIR
from tests.backend.conftest import STAND_IN_BUCKET, STAND_IN_KEY_ID, STAND_IN_SECRET
from tests.backend.upload_fakes import FILED, FOLDERS, Station, add_take, make_session
from tests.support.s3_stand_in import EVERYTHING, UPLOAD_ONLY, Key, StandIn

OTHER_BUCKET = "example-other-bucket"
OTHER_FOLDER = "incoming/moved"
#: The files of a take as the tests' recorder stand-in writes it, by their names inside the take.
TAKE_FILES = ("head.mp4", "pico/c/0", "zarr.json")


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    stand_in.buckets.add(OTHER_BUCKET)
    return Station(tmp_path, stand_in)


def _on(method: str, marker: str):
    return lambda sent, path: sent == method and marker in path


def _ledger(station: Station, session: Path) -> dict:
    """A batch's upload record as it is on disk."""
    return json.loads((station.out / LEDGER_DIR / f"{session.name}.json").read_text())


def _stop_part_way(station: Station, session: Path) -> None:
    """Send a take's first files and stop at its last: the storage stays busy for that one."""
    station.store.fail(5, status=503, code="SlowDown", matches=_on("PUT", "pico/c/0"))
    station.service.upload_now()
    station.service.round()
    assert station.state() == "stopped"
    entry = _ledger(station, session)["takes"][f"{session.name}/episode_0"]
    assert entry["state"] == "partial" and sorted(entry["done"]) == ["head.mp4", "zarr.json"]


def _point_elsewhere(station: Station, **changes) -> None:
    """Save changed settings, pass the test for them, and press Upload now."""
    station.service.save_settings(changes, "alex", merge=True)
    station.service.start_test()
    station.service.round()
    assert station.state() == "waiting", station.service.describe(True)["headline"]
    station.service.upload_now()
    station.service.round()


def _whole_at(store: StandIn, bucket: str, folder: str, take: str, directory: Path) -> None:
    """Every file of a take lies under ``folder`` of ``bucket`` with its content, and the list that says the
    take is complete names exactly those files."""
    for name in TAKE_FILES:
        assert store.objects.get((bucket, f"{folder}/{FILED}/{take}/{name}")) == (directory / name).read_bytes(), (
            name
        )
    listed = json.loads(store.objects[(bucket, f"{folder}/.upload-records/{FILED}/{take}.json")])
    assert sorted(file["name"] for file in listed["files"]) == sorted(TAKE_FILES)


@pytest.mark.parametrize("may", [UPLOAD_ONLY, EVERYTHING], ids=["a key that only uploads", "a key that may list"])
@pytest.mark.parametrize(
    ("changes", "bucket", "folder"),
    [
        ({"kept_folder": OTHER_FOLDER}, STAND_IN_BUCKET, OTHER_FOLDER),
        ({"bucket": OTHER_BUCKET}, OTHER_BUCKET, FOLDERS["kept_folder"]),
    ],
    ids=["another folder", "another bucket"],
)
def test_a_take_part_way_goes_whole_to_a_changed_destination(station: Station, may, changes, bucket, folder):
    station.store.keys[STAND_IN_KEY_ID].may = may
    session = make_session(station.out)
    add_take(session, 0, "kept")
    take = f"{session.name}/episode_0"
    station.set_up()
    _stop_part_way(station, session)
    _point_elsewhere(station, **changes)
    assert station.state() == "up_to_date"
    # Recorded as uploaded only with every one of its files where the settings now point.
    assert _ledger(station, session)["takes"][take]["state"] == "uploaded"
    _whole_at(station.store, bucket, folder, take, session / "episode_0")
    # The file beside the takes went there too, though nothing of it changed.
    assert (bucket, f"{folder}/{FILED}/{session.name}/config.yaml") in station.store.objects


def test_a_take_part_way_goes_whole_to_another_storage(station: Station, stand_in: StandIn):
    other = StandIn()
    other.buckets.add(STAND_IN_BUCKET)
    other.keys[STAND_IN_KEY_ID] = Key(STAND_IN_SECRET, may=UPLOAD_ONLY)
    try:
        stand_in.keys[STAND_IN_KEY_ID].may = UPLOAD_ONLY
        session = make_session(station.out)
        add_take(session, 0, "kept")
        take = f"{session.name}/episode_0"
        station.set_up()
        _stop_part_way(station, session)
        # Another address drops the key: it is entered again for the new storage, then tested.
        station.service.save_settings(station.settings(endpoint=other.url), "alex", merge=False)
        station.service.save_key(station.key(), "alex")
        station.service.start_test()
        station.service.round()
        station.service.upload_now()
        station.service.round()
        assert station.state() == "up_to_date"
        _whole_at(other, STAND_IN_BUCKET, FOLDERS["kept_folder"], take, session / "episode_0")
    finally:
        other.close()


def test_the_files_beside_the_takes_are_not_taken_as_sent_to_a_changed_destination(station: Station):
    station.store.keys[STAND_IN_KEY_ID].may = UPLOAD_ONLY
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    # The folder is corrected after the batch went; then one take's task is corrected, which sends it again.
    station.service.save_settings({"kept_folder": OTHER_FOLDER}, "alex", merge=True)
    station.service.start_test()
    station.service.round()
    station.service.takes_changed(session, ["episode_1"])
    station.service.round()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    # The take that goes again arrives whole with the file that describes its group, which did not change.
    _whole_at(station.store, STAND_IN_BUCKET, OTHER_FOLDER, f"{session.name}/episode_1", session / "episode_1")
    assert (STAND_IN_BUCKET, f"{OTHER_FOLDER}/{FILED}/{session.name}/config.yaml") in station.store.objects
    # The take that was uploaded whole before the change stays where it went, and is not sent again.
    assert station.puts(f"{session.name}/episode_0/head.mp4") == 1
    assert not station.sent(f"{OTHER_FOLDER}/{FILED}/{session.name}/episode_0/")


def test_settings_that_change_how_and_not_where_keep_what_was_sent(station: Station):
    station.store.keys[STAND_IN_KEY_ID].may = UPLOAD_ONLY
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _stop_part_way(station, session)
    _point_elsewhere(station, read_timeout_s=30, attempts=3)
    assert station.state() == "up_to_date"
    # The same destination under a new revision of the settings: the files already there are not sent again.
    assert station.puts("episode_0/head.mp4") == 1 and station.puts("episode_0/zarr.json") == 1
    _whole_at(
        station.store, STAND_IN_BUCKET, FOLDERS["kept_folder"], f"{session.name}/episode_0", session / "episode_0"
    )


def test_a_destination_changed_and_changed_back_trusts_only_what_it_was_recorded_for(station: Station):
    station.store.keys[STAND_IN_KEY_ID].may = UPLOAD_ONLY
    session = make_session(station.out)
    add_take(session, 0, "kept")
    take = f"{session.name}/episode_0"
    station.set_up()
    _stop_part_way(station, session)
    # Changed while it stays busy for the same file: the take starts over at the new folder and stops again.
    station.store.fail(5, status=503, code="SlowDown", matches=_on("PUT", "pico/c/0"))
    _point_elsewhere(station, kept_folder=OTHER_FOLDER)
    assert station.state() == "stopped"
    assert station.puts(f"{OTHER_FOLDER}/{FILED}/{take}/head.mp4") == 1
    # Back at the first folder, what is recorded is the second folder's progress: it is not counted there.
    _point_elsewhere(station, kept_folder=FOLDERS["kept_folder"])
    assert station.state() == "up_to_date"
    assert station.puts(f"{FOLDERS['kept_folder']}/{FILED}/{take}/head.mp4") == 2
    _whole_at(station.store, STAND_IN_BUCKET, FOLDERS["kept_folder"], take, session / "episode_0")


def test_records_written_before_progress_named_its_destination_are_still_read(station: Station):
    station.store.keys[STAND_IN_KEY_ID].may = UPLOAD_ONLY
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    first, second = (session / f"episode_{index}" for index in (0, 1))
    # A record as an earlier build left it: one take uploaded, one part-way, the group's files noted by name
    # alone, and no word of where any of it was sent.
    found = second.joinpath("head.mp4").stat()
    record = station.out / LEDGER_DIR / f"{session.name}.json"
    record.parent.mkdir(parents=True)
    record.write_text(
        json.dumps(
            {
                "schema": 1,
                "session_id": session.name,
                "takes": {
                    f"{session.name}/episode_0": {
                        "state": "uploaded",
                        "episode_id": f"{session.name}/episode_0",
                        "files": 3,
                        "bytes": 1,
                        "sha256": "0" * 64,
                        "uploaded_at": "2026-11-27T08:20:00+00:00",
                        "destination": "an-earlier-revision",
                    },
                    f"{session.name}/episode_1": {
                        "state": "partial",
                        "episode_id": f"{session.name}/episode_1",
                        "done": {"head.mp4": [found.st_size, found.st_mtime_ns, "1" * 64]},
                    },
                },
                "aligned": {},
                "groups": {f"kept:{session.name}": {"config.yaml": "2" * 64}},
                "changes": {},
            }
        )
    )
    station.set_up()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    # The finished take stays finished; the part-way take and the group's file are sent whole, since nothing
    # says they lie where the settings point.
    assert not [name for name in station.sent() if "/episode_0/" in name]
    _whole_at(station.store, STAND_IN_BUCKET, FOLDERS["kept_folder"], f"{session.name}/episode_1", second)
    assert (
        STAND_IN_BUCKET,
        f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/config.yaml",
    ) in station.store.objects
    kept = _ledger(station, session)
    assert kept["takes"][f"{session.name}/episode_0"]["destination"] == "an-earlier-revision"
    assert first.is_dir()
