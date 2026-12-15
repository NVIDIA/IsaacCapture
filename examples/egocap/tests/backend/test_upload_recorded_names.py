# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Names that come from files inside a session: a session directory may have been written by someone else.

A name read from a recording's own files is joined to a path only when it is one plain file name and the file
it names sits in the group itself; an object's name at the storage is never an absolute path of this computer,
and never leaves the folder it belongs to.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from egocap.recording.episode_layout import ROUTE_ATTR, manifest_path
from egocap_web import upload_plan as plan
from egocap_web import upload_service as service_module
from egocap_web import upload_text as text
from egocap_web.upload_ledger import LEDGER_DIR
from tests.backend.upload_fakes import FILED, FOLDERS, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


@pytest.mark.parametrize(
    ("name", "plain"),
    [
        ("head_camera_intrinsics.json", True),
        ("a name with spaces.txt", True),
        ("", False),
        (".", False),
        ("..", False),
        (".hidden", False),
        (".recording", False),
        ("../outside.txt", False),
        ("a/b.txt", False),
        ("a\\b.txt", False),
        ("/etc/hostname", False),
        ("with\0nul", False),
        (7, False),
        (None, False),
        (["a"], False),
    ],
)
def test_a_plain_file_name_has_no_separator_and_no_leading_dot(name, plain):
    assert plan.is_plain_name(name) is plain


def _hostile_names(outside: Path) -> dict[str, str]:
    """A session's record of preserved files as nobody's recorder writes it."""
    return {
        "head_camera_intrinsics.json": "d",
        "../../outside-the-recordings.txt": "d",
        ".recording/episode_0.json": "d",
        ".recording": "d",
        str(outside): "d",
        "a-link.txt": "d",
        "a-directory": "d",
        "": "d",
        "..": "d",
    }


def test_names_from_a_sessions_record_lead_nowhere_but_to_files_of_the_group_itself(tmp_path: Path):
    session = make_session(tmp_path / "recordings")
    outside = tmp_path / "elsewhere" / "private.txt"
    outside.parent.mkdir()
    outside.write_text("not a recording")
    (tmp_path / "outside-the-recordings.txt").write_text("not a recording either")
    (session / "head_camera_intrinsics.json").write_text("{}")
    (session / "a-link.txt").symlink_to(outside)
    (session / "a-directory").mkdir()
    (session / ".recording" / "calibration_assets.json").write_text(json.dumps(_hostile_names(outside)))
    names = plan.recorder_group_names(session)
    # Only plain names are taken from the record at all.
    assert names == {"zarr.json", "config.yaml", "head_camera_intrinsics.json", "a-link.txt", "a-directory"}
    # And of those, only regular files of the group itself are its files.
    assert plan.group_files(session, names) == [
        ("config.yaml", session / "config.yaml"),
        ("head_camera_intrinsics.json", session / "head_camera_intrinsics.json"),
    ]
    # The check is the function's own, whatever list of names it is handed.
    everything = frozenset({*_hostile_names(outside), "config.yaml"})
    assert [name for name, _path in plan.group_files(session, everything)] == [
        "config.yaml",
        "head_camera_intrinsics.json",
    ]


def test_a_group_reached_through_a_link_has_its_files_and_no_others(tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "config.yaml").write_text("meta: {}\n")
    linked = tmp_path / "linked"
    linked.symlink_to(real)
    assert plan.group_files(linked, frozenset({"config.yaml"})) == [("config.yaml", linked / "config.yaml")]


def test_nothing_outside_a_session_is_uploaded_on_the_word_of_its_record(station: Station, tmp_path: Path):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    outside = tmp_path / "elsewhere" / "private.txt"
    outside.parent.mkdir()
    outside.write_text("PRIVATE and not a recording")
    (station.out.parent / "outside-the-recordings.txt").write_text("PRIVATE as well")
    (session / "head_camera_intrinsics.json").write_text("{}")
    (session / ".recording" / "calibration_assets.json").write_text(json.dumps(_hostile_names(outside)))
    station.set_up()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    kept, name = FOLDERS["kept_folder"], session.name
    assert station.sent() == sorted(
        [
            f"{kept}/.upload-records/{name}.batch.json",
            f"{kept}/.upload-records/{FILED}/{name}/episode_0.json",
            f"{kept}/{FILED}/{name}/config.yaml",
            f"{kept}/{FILED}/{name}/head_camera_intrinsics.json",
            f"{kept}/{FILED}/{name}/episode_0/head.mp4",
            f"{kept}/{FILED}/{name}/episode_0/pico/c/0",
            f"{kept}/{FILED}/{name}/episode_0/zarr.json",
        ]
    )
    # No object is named after a path of this computer, and none holds what was outside the session.
    for sent in station.store.names("example-bucket"):
        assert ".." not in sent.split("/") and "//" not in sent and str(tmp_path) not in sent
        assert ".recording" not in sent.split("/")
    assert not any(b"PRIVATE" in body for body in station.store.objects.values())


@pytest.mark.parametrize(
    "parts",
    [
        ("incoming/bench", "/private/var/elsewhere/file.txt"),
        ("incoming/bench", "session", "../../outside.txt"),
        ("incoming/bench", "session", ".."),
        ("incoming/bench", "session", "./file"),
        ("incoming/bench", "", "file"),
        ("", "session", "file"),
        ("/incoming", "session", "file"),
        ("incoming/bench", "session", "with\0nul"),
    ],
)
def test_an_object_is_never_named_after_an_absolute_path_or_a_place_outside_its_folder(parts, caplog):
    with pytest.raises(service_module._LocalFailure) as refused:
        service_module.object_name(*parts)
    assert refused.value.kind == service_module.DISK
    assert "not a plain relative one" in caplog.text and "elsewhere" not in caplog.text


def test_object_names_are_the_folder_the_location_and_the_files_own_name():
    assert service_module.object_name("incoming/bench", "session/episode_0", "pico/c/0") == (
        "incoming/bench/session/episode_0/pico/c/0"
    )
    assert service_module.object_name("a", ".upload-records", "session/episode_0.json") == (
        "a/.upload-records/session/episode_0.json"
    )


def test_a_file_name_that_would_leave_its_take_sets_the_take_aside_and_sends_nothing_of_it(
    station: Station, monkeypatch
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    video = session / "episode_0" / "head.mp4"
    monkeypatch.setattr(service_module, "take_files", lambda directory: [("../../head.mp4", video)])
    station.service.upload_now()
    station.service.round()
    # The session's own files go, as for any take set aside; nothing of the take does, under any name.
    assert station.state() == "takes_held"
    assert [name for name in station.sent() if "episode_0" in name or "head.mp4" in name] == []


def test_a_groups_stamp_cannot_point_the_upload_record_at_another_file(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", studio="Studio A")
    group = station.out / "Studio A" / "20261127_081500"
    stamp = json.loads((group / "zarr.json").read_text())
    before = sorted(path.name for path in station.out.iterdir())
    for hostile in (
        "../../elsewhere|group",
        "/tmp/elsewhere|group",
        ".hidden|group",
        "no-such-session|group",
        "|g",
    ):
        stamp["attributes"][ROUTE_ATTR] = hostile
        (group / "zarr.json").write_text(json.dumps(stamp))
        station.service.takes_changed(group, ["episode_0"])
    # No record was read or written anywhere on the word of the stamp.
    assert sorted(path.name for path in station.out.iterdir()) == before
    assert not (station.out / LEDGER_DIR).exists() and not list(station.out.parent.glob("*.json"))
    # The stamp of the session that owns the group is taken as before.
    stamp["attributes"][ROUTE_ATTR] = f"{session.name}|Studio A/20261127_081500"
    (group / "zarr.json").write_text(json.dumps(stamp))
    station.service.takes_changed(group, ["episode_0"])
    assert sorted(path.name for path in (station.out / LEDGER_DIR).iterdir()) == [f"{session.name}.json"]


@pytest.mark.parametrize("name", ["../elsewhere", "a/b", ".egocap", "", "/etc"])
def test_the_days_report_is_told_nothing_for_a_name_that_is_not_a_sessions(station: Station, name):
    assert station.service.take_states(name) == {}


def test_a_record_whose_words_about_its_place_are_not_of_the_expected_shape_is_not_planned(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept", studio="Studio A")
    add_take(session, 1, "kept")
    record = manifest_path(session, 0)
    stored = json.loads(record.read_text())
    for assignment in ({}, {"group": 7, "slot": 0}, {"slot": 0}, "somewhere", ["Studio A/x", 0]):
        stored["assignment"] = assignment
        record.write_text(json.dumps(stored))
        os.utime(session / ".recording")
        batch = plan.plan_batch(tmp_path.resolve(), tmp_path.resolve() / session.name)
        # The take whose record is odd is left out, counted or not; the other is planned as ever.
        assert [take.index for take in batch.takes] == [1]


@pytest.mark.parametrize(
    "name",
    ["line\nbreak.json", "esc\x1b[31m.json", "tab\tname.json", "del\x7f.json", "next\x85line", "sep ", "par "],
)
def test_a_name_with_a_control_character_is_no_name_and_no_piece_of_an_object_name(name, caplog):
    assert plan.has_control_character(name) and plan.is_plain_name(name) is False
    with pytest.raises(service_module._LocalFailure):
        service_module.object_name("incoming/bench", "session", name)
    # Nothing of the name is logged: it would put the escape into whoever reads the log.
    assert name not in caplog.text and "\x1b" not in caplog.text


def _outside(tmp_path: Path) -> Path:
    outside = tmp_path / "elsewhere" / "private.txt"
    outside.parent.mkdir(exist_ok=True)
    outside.write_text("PRIVATE and not a recording")
    return outside


def test_a_take_that_holds_a_file_with_a_second_name_is_held_whole_and_said_to_be(
    station: Station, tmp_path: Path
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    add_take(session, 2, "flagged")
    os.link(_outside(tmp_path), session / "episode_1" / "also-named-here.json")
    (session / "episode_2" / "esc\x1b[31m.json").write_text("{}")
    assert plan.holds_odd_file(session / "episode_1") and plan.holds_odd_file(session / "episode_2")
    assert not plan.holds_odd_file(session / "episode_0")
    # Whoever lists the files gets neither of the two.
    assert "also-named-here.json" not in [name for name, _path in plan.take_files(session / "episode_1")]
    assert [name for name, _path in plan.take_files(session / "episode_2")] == [
        "head.mp4",
        "zarr.json",
        "pico/c/0",
    ]
    batch = plan.plan_batch(station.out.resolve(), station.out.resolve() / session.name)
    assert [take.index for take in batch.takes] == [0] and batch.never == {"odd": 2}
    station.set_up()
    station.service.upload_now()
    station.service.round()
    told = station.service.describe(True)
    (row,) = told["batches"]
    # The good take is uploaded; the two are held, said in a sentence of their own, and nothing waits forever.
    assert told["state"] == "takes_held" and row["state"] == "uploaded" and row["never"] == {"odd": 2}
    assert row["sentence"].endswith(text.odd_takes(2)) and text.odd_takes(1).startswith("1 take holds a file")
    assert not any("episode_1" in name or "episode_2" in name for name in station.sent())
    assert not any(b"PRIVATE" in body for body in station.store.objects.values())
    states = station.service.take_states(session.name)
    assert states[f"{session.name}/episode_1"] == {"state": "never", "at": None, "word": text.UPLOAD_WORDS["odd"]}
    assert states[f"{session.name}/episode_0"]["state"] == "uploaded"


def test_a_directory_with_a_control_character_in_its_name_holds_the_take_too(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    odd = session / "episode_0" / "line\nbreak"
    odd.mkdir()
    (odd / "inside.json").write_text("{}")
    assert plan.holds_odd_file(session / "episode_0")
    assert [name for name, _path in plan.take_files(session / "episode_0")] == [
        "head.mp4",
        "zarr.json",
        "pico/c/0",
    ]


def test_a_second_name_that_appears_after_the_batch_was_looked_at_holds_the_take_at_the_send(
    station: Station, tmp_path: Path
):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "kept", aligned=True)
    station.set_up()
    station.service.round()
    assert station.service.describe(True)["waiting"]["takes"] == 2
    # After the look, before the send: a file of the first take, and one of the second take's copy.
    os.link(_outside(tmp_path), session / "episode_0" / "also-named-here.json")
    os.link(_outside(tmp_path), station.out / f"{session.name}_aligned" / "episode_1" / "also-named-here.json")
    station.service.upload_now()
    station.service.round()
    told = station.service.describe(True)
    (row,) = told["batches"]
    assert told["state"] == "takes_held" and row["never"] == {"odd": 1}
    assert (row["takes"], row["takes_uploaded"], row["copies"], row["copies_uploaded"]) == (1, 1, 0, 0)
    sent = station.sent()
    # Nothing of the held take, its copy included; the other take, and not its copy.
    assert not any("/episode_0/" in name for name in sent) and any("/episode_1/head.mp4" in name for name in sent)
    assert not any(name.startswith(FOLDERS["aligned_folder"]) and "/episode_" in name for name in sent)
    assert not any(b"PRIVATE" in body for body in station.store.objects.values())
    # Nothing is tried again and again: the next rounds send nothing more.
    requests = len(station.store.requests)
    station.service.round()
    assert len(station.store.requests) == requests


def test_a_copy_that_already_holds_a_second_name_is_not_sent_and_its_take_is(station: Station, tmp_path: Path):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    os.link(_outside(tmp_path), station.out / f"{session.name}_aligned" / "episode_0" / "also-named-here.json")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    (row,) = station.service.describe(True)["batches"]
    assert (row["state"], row["takes_uploaded"], row["copies"]) == ("uploaded", 1, 0)
    assert not any(b"PRIVATE" in body for body in station.store.objects.values())


def test_a_file_that_goes_away_while_a_take_is_looked_over_is_nothing_to_hold_it_for(tmp_path: Path, monkeypatch):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    real = os.lstat

    def gone(path, *arguments, **named):
        if str(path).endswith("head.mp4"):
            raise FileNotFoundError(path)
        return real(path, *arguments, **named)

    monkeypatch.setattr(plan.os, "lstat", gone)
    assert plan.holds_odd_file(session / "episode_0") is False


def test_files_beside_the_takes_are_taken_by_their_own_spelling_and_never_with_a_second_name(
    station: Station, tmp_path: Path
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    (session / "head_camera_intrinsics.json").write_text("{}")
    os.link(_outside(tmp_path), session / "also-named-here.json")
    recorded = {"head_camera_intrinsics.json": "d", "CONFIG.YAML": "d", "Head_Camera_Intrinsics.JSON": "d"}
    recorded["also-named-here.json"] = "d"
    (session / ".recording" / "calibration_assets.json").write_text(json.dumps(recorded))
    names = plan.recorder_group_names(session)
    # Where the file system is blind to case the other spellings name the same files; they are sent once.
    assert [name for name, _path in plan.group_files(session, names)] == [
        "config.yaml",
        "head_camera_intrinsics.json",
    ]
    station.set_up()
    station.service.upload_now()
    station.service.round()
    beside = [name for name in station.sent() if "/episode_0/" not in name and ".upload-records" not in name]
    kept = FOLDERS["kept_folder"]
    assert beside == [
        f"{kept}/{FILED}/{session.name}/config.yaml",
        f"{kept}/{FILED}/{session.name}/head_camera_intrinsics.json",
    ]
    assert not any(b"PRIVATE" in body for body in station.store.objects.values())


def test_a_session_that_is_a_link_to_a_directory_elsewhere_is_not_uploaded(station: Station, tmp_path: Path):
    real = make_session(tmp_path / "another-disk", session_name(clock="090000", tail="linked"))
    add_take(real, 0, "kept")
    (station.out / real.name).symlink_to(real, target_is_directory=True)
    own = make_session(station.out)
    add_take(own, 0, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    told = station.service.describe(True)
    assert [row["id"] for row in told["batches"]] == [own.name] and told["state"] == "up_to_date"
    assert not any("linked" in name for name in station.sent())


def test_a_session_or_a_group_whose_own_name_has_a_control_character_stops_nothing(station: Station):
    # Named after today, like every session here: a batch of an earlier day leaves the list once uploaded.
    odd = make_session(station.out, session_name(clock="110000", tail="odd") + "\nname")
    add_take(odd, 0, "kept")
    routed = make_session(station.out, session_name(clock="120000", tail="routed"))
    add_take(routed, 0, "kept", studio="Studio\x1b[31m A")
    add_take(routed, 1, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    told = station.service.describe(True)
    # The session with such a name is no session to upload; the take in such a group is not where a record
    # may point (the recording library's own check) and is counted as never uploaded; everything else goes,
    # and nothing is stopped for them.
    assert told["state"] == "up_to_date" and [row["id"] for row in told["batches"]] == [routed.name]
    assert told["batches"][0]["never"] == {"missing": 1} and told["batches"][0]["takes_uploaded"] == 1
    sent = station.sent()
    assert any(f"{routed.name}/episode_1/head.mp4" in name for name in sent)
    assert not any(plan.has_control_character(name) for name in station.store.names("example-bucket"))
    # No record of its own is made under the odd name either.
    assert sorted(path.name for path in (station.out / LEDGER_DIR).iterdir()) == [f"{routed.name}.json"]
