# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An operator's pair of glove calibration files taken out of the station: read for a page to download, and
copied into a folder somebody names. What is read, where a copy may go, how it is written, what the service
refuses, and the two routes. The service and its routes run against the production CaptureServer with mock
acquisition; the bytes are made up, and no real glove is involved.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from egocap_web import glove_pairs as pairs
from egocap_web import glove_service as service
from egocap_web.glove_routes import router
from egocap_web.glove_service import GloveRefusal
from tests.backend.glove_rig import Rig, write_pair
from tests.backend.test_glove_routes import _client
from tests.backend.test_glove_service import _capturing
from tests.capture_server.calibration_helpers import start_station, stop_station

TOKEN = "the-control-token"
AUTH = {"X-Control-Token": TOKEN}
HELD = {"left": b"\x00the left file\xff", "right": b"\x00the right file\xff"}
THERE = {"left": b"a left file that was there", "right": b"a right file that was there"}
ALEX = ("Alex_left.mcal", "Alex_right.mcal")


def _files(folder: Path) -> dict[str, bytes]:
    """Every file of the folder, working files included."""
    return {entry.name: entry.read_bytes() for entry in folder.iterdir() if entry.is_file()}


def _station(tmp_path: Path, operator: str = "Alex") -> Path:
    """A glove calibration folder that holds the operator's pair."""
    folder = tmp_path / "gloves"
    write_pair(folder, operator, HELD["left"], HELD["right"])
    return folder


def _out(tmp_path: Path) -> Path:
    """An empty folder to copy into."""
    folder = tmp_path / "carry"
    folder.mkdir()
    return folder


def _copy(
    destination: Path, station: Path, *, replace: bool = False, recordings: Path | None = None, operator="Alex"
):
    """Write the made-up pair's copies into a folder, as the service has it done."""
    return pairs.write_copies(
        destination, pairs.pair_for(operator), HELD, replace=replace, station=station, recordings=recordings
    )


def _refusal(work) -> str:
    """The sentence a piece of folder work refuses with."""
    with pytest.raises(pairs.SaveError) as refused:
        work()
    return str(refused.value)


@pytest.fixture(autouse=True)
def capture_settled_as_soon_as_it_runs(monkeypatch):
    """Have capture count as settled the moment it runs again, as the other glove tests do."""
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.0)


@pytest.fixture
async def rig(tmp_path, monkeypatch, unused_tcp_port):
    """A glove service on a running station whose folder holds Alex's pair, with a recordings output beside it."""
    station = await start_station(tmp_path, monkeypatch, unused_tcp_port)
    write_pair(station.directory, "Alex", HELD["left"], HELD["right"])
    recordings = tmp_path / "recordings"
    (recordings / "session_1").mkdir(parents=True)
    made = Rig(station, recordings=recordings)
    made.station, made.recordings = station, recordings
    try:
        yield made
    finally:
        await made.close()
        await stop_station(station)


@pytest.fixture
async def page(rig):
    """A page's requests to the glove routes of an application whose glove service is the rig's."""
    small = FastAPI()
    small.include_router(router)
    small.state.gloves = rig.gloves
    small.state.recording_context = type("Context", (), {"control_token": TOKEN})()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=small), base_url="http://backend") as client:
        yield client


# --- what is read ------------------------------------------------------------------------------------------------


def test_a_pair_is_read_as_the_folder_holds_it_under_either_spelling(tmp_path):
    station = _station(tmp_path)
    assert pairs.stored_files(station, "Alex") == HELD
    # The spelling that is only read is the operator's pair where it stands alone.
    (station / "SamLeft.mcal").write_bytes(b"sam left")
    (station / "SamRight.mcal").write_bytes(b"sam right")
    assert pairs.stored_files(station, "Sam") == {"left": b"sam left", "right": b"sam right"}
    # A name written by its numbers is read from its encoded names.
    write_pair(station, "José", b"j left", b"j right")
    assert pairs.stored_files(station, "José") == {"left": b"j left", "right": b"j right"}


def test_nothing_is_read_for_an_operator_without_a_whole_pair_of_plain_files(tmp_path):
    station = _station(tmp_path)
    nothing = pairs.NOTHING_TO_TAKE.format
    for operator in ("Sam", "alex", "../Alex", "/etc/passwd"):
        with pytest.raises(pairs.NoPairToTake) as refused:
            pairs.stored_files(station, operator)
        assert str(refused.value) == nothing(operator=operator)
    # One hand alone, an empty file and a link are no pair to hand out: none of them is ever loaded.
    (station / "Sam_left.mcal").write_bytes(b"sam left")
    assert _refusal(lambda: pairs.stored_files(station, "Sam")) == nothing(operator="Sam")
    (station / "Sam_right.mcal").write_bytes(b"")
    assert _refusal(lambda: pairs.stored_files(station, "Sam")) == nothing(operator="Sam")
    (station / "Sam_right.mcal").unlink()
    (station / "Sam_right.mcal").symlink_to(station / ALEX[1])
    assert _refusal(lambda: pairs.stored_files(station, "Sam")) == nothing(operator="Sam")
    with pytest.raises(pairs.NoPairToTake) as refused:
        pairs.stored_files(station, "李" * 30)
    assert str(refused.value) == pairs.TOO_LONG.format(operator="李" * 30)


def test_a_folder_that_cannot_be_read_and_a_file_past_the_limit_are_said_and_are_not_a_missing_pair(
    tmp_path, monkeypatch
):
    station = _station(tmp_path)
    monkeypatch.setattr(pairs, "MAX_TAKEN_BYTES", len(HELD["left"]) - 1)
    with pytest.raises(pairs.SaveError) as refused:
        pairs.stored_files(station, "Alex")
    assert not isinstance(refused.value, pairs.NoPairToTake)
    assert str(refused.value) == pairs.TAKEN_TOO_LARGE.format(operator="Alex")
    with pytest.raises(pairs.SaveError) as refused:
        pairs.stored_files(tmp_path / "not there", "Alex")
    assert not isinstance(refused.value, pairs.NoPairToTake)
    assert str(refused.value) == pairs.TAKEN_UNREADABLE.format(operator="Alex")


# --- where a copy may go -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "typed", [None, 7, "", "   ", "carry", "./carry", "../carry", "~/carry", "~", "/tmp/a\0b"]
)
def test_only_a_full_path_is_taken_for_the_folder_of_a_copy(typed):
    assert _refusal(lambda: pairs.copy_destination(typed)) == pairs.COPY_NEEDS_FOLDER


def test_a_full_path_is_taken_as_typed_without_the_blanks_around_it(tmp_path):
    assert pairs.copy_destination(f"  {tmp_path}\n") == tmp_path


def test_a_copy_goes_only_into_a_folder_that_is_there_and_creates_none(tmp_path):
    station = _station(tmp_path)
    missing = tmp_path / "not" / "made"
    assert _refusal(lambda: _copy(missing, station)) == pairs.COPY_NO_FOLDER
    assert not (tmp_path / "not").exists()
    a_file = tmp_path / "notes.txt"
    a_file.write_bytes(b"notes")
    assert _refusal(lambda: _copy(a_file, station)) == pairs.COPY_NOT_A_FOLDER
    assert _refusal(lambda: _copy(a_file / "inside", station)) == pairs.COPY_NO_FOLDER
    assert a_file.read_bytes() == b"notes"


def test_a_folder_that_cannot_be_looked_at_is_refused_as_that(tmp_path, monkeypatch):
    station, out = _station(tmp_path), _out(tmp_path)

    def denied(path, *, strict=False):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os.path, "realpath", denied)
    assert _refusal(lambda: _copy(out, station)) == pairs.COPY_UNREACHABLE
    assert _files(out) == {}


def test_a_copy_never_goes_into_the_glove_calibration_folder_or_the_recordings_however_they_are_reached(tmp_path):
    station = _station(tmp_path)
    recordings = tmp_path / "recordings"
    session = recordings / "session_1" / "episode_1"
    session.mkdir(parents=True)
    (station / "kept").mkdir()
    before = _files(station)
    links = tmp_path / "links"
    links.mkdir()
    (links / "to-gloves").symlink_to(station, target_is_directory=True)
    (links / "to-recordings").symlink_to(recordings, target_is_directory=True)
    (links / "to-session").symlink_to(session, target_is_directory=True)
    for folder in (
        station,
        station / "kept",
        links / "to-gloves",
        links / "to-gloves" / "kept",
        station / ".." / "gloves",
    ):
        assert _refusal(lambda at=folder: _copy(at, station, recordings=recordings)) == pairs.COPY_INTO_STATION
    for folder in (
        recordings,
        session,
        links / "to-recordings",
        links / "to-session",
        links / "to-recordings" / "session_1",
    ):
        assert _refusal(lambda at=folder: _copy(at, station, recordings=recordings)) == pairs.COPY_INTO_RECORDINGS
    assert _files(station) == before and _files(recordings) == {} and _files(session) == {}
    # A recordings output that is not there yet holds nothing, and a folder beside the two is free.
    beside = _out(tmp_path)
    assert _copy(beside, station, recordings=tmp_path / "no-recordings-yet") == beside.resolve()


def test_a_linked_folder_is_written_through_and_named_as_what_it_is(tmp_path):
    station, out = _station(tmp_path), _out(tmp_path)
    link = tmp_path / "stick"
    link.symlink_to(out, target_is_directory=True)
    assert _copy(link, station) == out.resolve()
    assert _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}


# --- how a copy is written ---------------------------------------------------------------------------------------


def test_copies_are_named_from_the_operator_and_the_hand_and_nothing_else_is_left_in_the_folder(tmp_path):
    station, out = _station(tmp_path), _out(tmp_path)
    (out / "notes.txt").write_bytes(b"notes")
    # What an earlier attempt that died left behind is no obstacle.
    (out / f".{ALEX[0]}.copying").write_bytes(b"half a file")
    assert _copy(out, station) == out.resolve()
    assert _files(out) == {"notes.txt": b"notes", ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}
    assert _copy(out, station, operator="José") == out.resolve()
    assert {"Jos.e9-_left.mcal", "Jos.e9-_right.mcal"} <= set(_files(out))
    assert _files(station) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}


@pytest.mark.parametrize("there", [("left", "right"), ("left",), ("right",)])
def test_files_already_there_are_left_alone_and_named_unless_replacing_is_asked_for(tmp_path, there):
    station, out = _station(tmp_path), _out(tmp_path)
    names = dict(zip(("left", "right"), ALEX, strict=True))
    for side in there:
        (out / names[side]).write_bytes(THERE[side])
    before = _files(out)
    with pytest.raises(pairs.CopyExists) as refused:
        _copy(out, station)
    assert refused.value.sides == there
    which = "left and right files are" if len(there) == 2 else f"a {there[0]} file is"
    assert str(refused.value) == f"{which} for Alex already in that folder; nothing was replaced"
    assert _files(out) == before
    assert _copy(out, station, replace=True) == out.resolve()
    assert _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}


def test_a_folder_or_a_link_under_a_copys_name_is_never_replaced(tmp_path):
    station, out = _station(tmp_path), _out(tmp_path)
    elsewhere = tmp_path / "elsewhere.mcal"
    elsewhere.write_bytes(b"somebody else's")
    (out / ALEX[0]).symlink_to(elsewhere)
    (out / ALEX[1]).mkdir()
    for replace in (False, True):
        assert _refusal(lambda r=replace: _copy(out, station, replace=r)) == pairs.COPY_NAME_TAKEN.format(
            operator="Alex"
        )
    assert elsewhere.read_bytes() == b"somebody else's" and (out / ALEX[0]).is_symlink()
    assert (out / ALEX[1]).is_dir() and sorted(os.listdir(out)) == sorted(ALEX)


@pytest.mark.parametrize("step", ["_write_new", "_place_new", "_rename"])
@pytest.mark.parametrize("had", [True, False])
@pytest.mark.parametrize("failing_call", [1, 2])
def test_a_copy_that_fails_at_any_step_leaves_the_folder_as_it_was(tmp_path, monkeypatch, step, had, failing_call):
    station, out = _station(tmp_path), _out(tmp_path)
    if had:
        (out / ALEX[0]).write_bytes(THERE["left"])
        (out / ALEX[1]).write_bytes(THERE["right"])
    before = _files(out)
    real, calls = getattr(pairs, step), []

    def failing(*args):
        calls.append(args)
        if len(calls) == failing_call:
            raise OSError(28, "No space left on device")
        return real(*args)

    monkeypatch.setattr(pairs, step, failing)
    if step == "_rename" and not had:
        # Nothing is set aside where nothing was there, so that step is never reached.
        assert _copy(out, station, replace=True) == out.resolve() and calls == []
        return
    assert _refusal(lambda: _copy(out, station, replace=True)) == pairs.COPY_NOT_WRITTEN
    assert _files(out) == before


def test_a_copy_that_cannot_be_undone_says_to_look_in_the_folder(tmp_path, monkeypatch):
    station, out = _station(tmp_path), _out(tmp_path)
    (out / ALEX[0]).write_bytes(THERE["left"])
    (out / ALEX[1]).write_bytes(THERE["right"])
    real, calls = pairs._rename, []

    def failing(*args):
        calls.append(args)
        # The right file cannot be set aside, and then the left one cannot be put back either.
        if len(calls) >= 2:
            raise OSError(5, "Input/output error")
        return real(*args)

    monkeypatch.setattr(pairs, "_rename", failing)
    assert _refusal(lambda: _copy(out, station, replace=True)) == pairs.COPY_NOT_UNDONE.format(operator="Alex")
    assert not any(name.endswith(".copying") for name in _files(out))


def test_a_folder_whose_entries_cannot_be_examined_gets_no_copy(tmp_path, monkeypatch):
    station, out = _station(tmp_path), _out(tmp_path)

    def denied(path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(pairs, "_there", denied)
    assert _refusal(lambda: _copy(out, station)) == pairs.COPY_NOT_WRITTEN
    assert _files(out) == {}


def test_a_disk_without_hard_links_still_never_replaces_a_file_that_is_there(tmp_path, monkeypatch):
    station, out = _station(tmp_path), _out(tmp_path)

    def unsupported(source, destination):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(os, "link", unsupported)
    assert _copy(out, station) == out.resolve()
    assert _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}
    # A file that appears under the name after the look for it is found by the step that places the copy.
    written = out / "written"
    written.write_bytes(b"new")
    (out / "taken").write_bytes(b"there first")
    with pytest.raises(FileExistsError):
        pairs._place_new(written, out / "taken")
    assert (out / "taken").read_bytes() == b"there first" and written.read_bytes() == b"new"


def test_placing_a_copy_refuses_a_name_that_is_taken_and_leaves_no_second_name_behind(tmp_path):
    written, taken = tmp_path / "written", tmp_path / "taken"
    written.write_bytes(b"new")
    taken.write_bytes(b"there first")
    with pytest.raises(FileExistsError):
        pairs._place_new(written, taken)
    assert taken.read_bytes() == b"there first"
    pairs._place_new(written, tmp_path / "free")
    assert _files(tmp_path) == {"taken": b"there first", "free": b"new"}


# --- the service -------------------------------------------------------------------------------------------------


async def _refused(work) -> tuple[int, str]:
    """The status and the sentence the service refuses with."""
    with pytest.raises(GloveRefusal) as refusal:
        await work
    return refusal.value.status, refusal.value.detail


async def test_each_hands_file_is_handed_out_as_it_is_under_the_name_a_calibration_is_saved_under(rig):
    assert await rig.gloves.stored_file("Alex", "left") == (ALEX[0], HELD["left"])
    assert await rig.gloves.stored_file(" Alex ", "right") == (ALEX[1], HELD["right"])
    # A pair read under the other spelling leaves under the names every station writes.
    (rig.station.directory / "SamLeft.mcal").write_bytes(b"sam left")
    (rig.station.directory / "SamRight.mcal").write_bytes(b"sam right")
    assert await rig.gloves.stored_file("Sam", "left") == ("Sam_left.mcal", b"sam left")
    assert await rig.gloves.stored_file("Sam", "right") == ("Sam_right.mcal", b"sam right")


async def test_nothing_is_handed_out_without_a_name_a_hand_or_a_pair(rig):
    for side in ("both", "", None, "../left", "Left", ALEX[0]):
        assert await _refused(rig.gloves.stored_file("Alex", side)) == (400, service.WHICH_GLOVE)
    assert await _refused(rig.gloves.stored_file("  ", "left")) == (400, service.ENTER_OPERATOR)
    assert await _refused(rig.gloves.stored_file("李" * 30, "left")) == (
        400,
        pairs.TOO_LONG.format(operator="李" * 30),
    )
    assert await _refused(rig.gloves.stored_file("Sam", "left")) == (
        404,
        pairs.NOTHING_TO_TAKE.format(operator="Sam"),
    )
    # A pair that is there but cannot be read is not said to be missing.
    (rig.station.directory / ALEX[0]).write_bytes(b"x" * 64)
    service_limit = pairs.MAX_TAKEN_BYTES
    try:
        pairs.MAX_TAKEN_BYTES = 32
        assert await _refused(rig.gloves.stored_file("Alex", "left")) == (
            409,
            pairs.TAKEN_TOO_LARGE.format(operator="Alex"),
        )
    finally:
        pairs.MAX_TAKEN_BYTES = service_limit


async def test_a_copy_is_written_where_the_page_says_and_the_answer_and_the_log_say_where(rig, tmp_path, caplog):
    out = _out(tmp_path)
    link = tmp_path / "stick"
    link.symlink_to(out, target_is_directory=True)
    before = _files(rig.station.directory)
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap.glove_service"):
        written = await rig.gloves.copy_out("Alex", f" {link} ")
    assert written == {"folder": str(out.resolve()), "left": ALEX[0], "right": ALEX[1]}
    assert _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}
    assert _files(rig.station.directory) == before
    said = [record for record in caplog.records if "were copied to the folder" in record.getMessage()]
    assert [(record.levelno, str(out.resolve()) in record.getMessage()) for record in said] == [
        (logging.INFO, True)
    ]


async def test_a_copy_is_refused_for_a_folder_that_will_not_do_and_writes_nothing(rig, tmp_path):
    out = _out(tmp_path)
    a_file = tmp_path / "notes.txt"
    a_file.write_bytes(b"notes")
    link = tmp_path / "to-recordings"
    link.symlink_to(rig.recordings, target_is_directory=True)
    before = _files(rig.station.directory)
    for folder, status, sentence in (
        ("carry", 400, pairs.COPY_NEEDS_FOLDER),
        ("~/carry", 400, pairs.COPY_NEEDS_FOLDER),
        (None, 400, pairs.COPY_NEEDS_FOLDER),
        (["/tmp"], 400, pairs.COPY_NEEDS_FOLDER),
        (str(tmp_path / "not there"), 409, pairs.COPY_NO_FOLDER),
        (str(a_file), 409, pairs.COPY_NOT_A_FOLDER),
        (str(rig.station.directory), 409, pairs.COPY_INTO_STATION),
        (str(rig.recordings), 409, pairs.COPY_INTO_RECORDINGS),
        (str(rig.recordings / "session_1"), 409, pairs.COPY_INTO_RECORDINGS),
        (str(link / "session_1"), 409, pairs.COPY_INTO_RECORDINGS),
    ):
        assert await _refused(rig.gloves.copy_out("Alex", folder)) == (status, sentence)
    assert await _refused(rig.gloves.copy_out("Sam", str(out))) == (
        404,
        pairs.NOTHING_TO_TAKE.format(operator="Sam"),
    )
    assert await _refused(rig.gloves.copy_out(None, str(out))) == (400, service.ENTER_OPERATOR)
    assert _files(out) == {} and _files(rig.station.directory) == before
    assert _files(rig.recordings) == {} and _files(rig.recordings / "session_1") == {}
    assert not (tmp_path / "not there").exists() and a_file.read_bytes() == b"notes"


async def test_files_already_in_the_folder_are_replaced_only_when_the_request_says_exactly_so(rig, tmp_path):
    out = _out(tmp_path)
    (out / ALEX[0]).write_bytes(THERE["left"])
    (out / ALEX[1]).write_bytes(THERE["right"])
    for replacing in (False, None, "true", 1, "yes"):
        with pytest.raises(GloveRefusal) as refusal:
            await rig.gloves.copy_out("Alex", str(out), replacing)
        assert (refusal.value.status, refusal.value.exists) == (409, ("left", "right"))
        assert (
            refusal.value.detail
            == "left and right files are for Alex already in that folder; nothing was replaced"
        )
        assert _files(out) == {ALEX[0]: THERE["left"], ALEX[1]: THERE["right"]}
    await rig.gloves.copy_out("Alex", str(out), True)
    assert _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}


async def test_a_copy_that_fails_while_it_is_written_leaves_both_files_as_they_were(rig, tmp_path, monkeypatch):
    out = _out(tmp_path)
    (out / ALEX[0]).write_bytes(THERE["left"])
    (out / ALEX[1]).write_bytes(THERE["right"])
    real, calls = pairs._place_new, []

    def failing(*args):
        calls.append(args)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real(*args)

    monkeypatch.setattr(pairs, "_place_new", failing)
    assert await _refused(rig.gloves.copy_out("Alex", str(out), True)) == (409, pairs.COPY_NOT_WRITTEN)
    assert _files(out) == {ALEX[0]: THERE["left"], ALEX[1]: THERE["right"]}


async def test_nothing_is_handed_out_or_copied_while_the_gloves_are_being_calibrated_but_a_take_holds_neither(
    rig, tmp_path
):
    out = _out(tmp_path)
    await _capturing(rig)
    # A take reads the files and changes none, so it stands in the way of neither.
    rig.blocked = "finish the take being recorded first"
    assert await rig.gloves.stored_file("Alex", "left") == (ALEX[0], HELD["left"])
    assert (await rig.gloves.copy_out("Alex", str(out)))["folder"] == str(out.resolve())
    rig.blocked = None
    for name in ALEX:
        (out / name).unlink()
    await rig.gloves.start_calibration("Sam")
    for operator in ("Alex", "Sam"):
        assert await _refused(rig.gloves.stored_file(operator, "left")) == (409, service.ALREADY_CALIBRATING)
        assert await _refused(rig.gloves.copy_out(operator, str(out))) == (409, service.ALREADY_CALIBRATING)
        assert await _refused(rig.gloves.copy_out(operator, str(out), True)) == (409, service.ALREADY_CALIBRATING)
    assert _files(out) == {}


async def test_a_backend_that_was_not_given_the_folder_hands_nothing_out(tmp_path, monkeypatch, unused_tcp_port):
    station = await start_station(tmp_path, monkeypatch, unused_tcp_port)
    rig, out = Rig(station, folder=None), _out(tmp_path)
    try:
        assert await _refused(rig.gloves.stored_file("Alex", "left")) == (409, service.NO_FOLDER_TO_TAKE)
        assert await _refused(rig.gloves.copy_out("Alex", str(out))) == (409, service.NO_FOLDER_TO_TAKE)
        assert _files(out) == {}
    finally:
        await rig.close()
        await stop_station(station)


async def test_a_glove_calibration_folder_that_does_not_answer_is_said(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(service, "_FOLDER_SECONDS", 0.2)
    real, release = pairs.stored_files, threading.Event()

    def slow(*args):
        release.wait(10.0)
        return real(*args)

    monkeypatch.setattr(service, "stored_files", slow)
    try:
        assert await _refused(rig.gloves.stored_file("Alex", "left")) == (503, service.TAKE_NO_ANSWER)
        assert await _refused(rig.gloves.copy_out("Alex", str(_out(tmp_path)))) == (503, service.TAKE_NO_ANSWER)
    finally:
        release.set()


async def test_a_folder_that_does_not_take_a_copy_in_time_is_said_and_holds_up_nothing_but_the_next_copy(
    rig, tmp_path, monkeypatch
):
    out = _out(tmp_path)
    # Zero is a timeout that has already run out: the copy is blocked until released, so it is never done
    # in time however loaded the machine is, and no wall-clock margin is involved.
    monkeypatch.setattr(service, "_SAVE_SECONDS", 0)
    real, release = pairs.write_copies, threading.Event()

    def slow(*args, **kwargs):
        release.wait(10.0)
        return real(*args, **kwargs)

    monkeypatch.setattr(service, "write_copies", slow)
    try:
        assert await _refused(rig.gloves.copy_out("Alex", str(out))) == (503, service.COPY_SLOW)
        # While that folder still holds the copy, no other is sent after it; the station's own folder answers.
        assert await _refused(rig.gloves.copy_out("Alex", str(out))) == (503, service.COPY_STILL_OUT)
        assert await rig.gloves.stored_file("Alex", "left") == (ALEX[0], HELD["left"])
        assert _files(out) == {}
    finally:
        release.set()

    async def arrived() -> bool:
        return _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}

    for _ in range(500):
        if await arrived():
            break
        await asyncio.sleep(0.02)
    assert await arrived()
    # Once it has answered, a copy is taken again; the wait is long again, as a real folder is given time.
    monkeypatch.setattr(service, "_SAVE_SECONDS", 30.0)
    with pytest.raises(GloveRefusal) as refusal:
        await rig.gloves.copy_out("Alex", str(out))
    assert refusal.value.exists == ("left", "right")


async def test_a_service_that_is_shutting_down_takes_no_copy(rig, tmp_path):
    out = _out(tmp_path)
    await rig.gloves.aclose()
    assert await _refused(rig.gloves.copy_out("Alex", str(out))) == (503, service.TAKE_NO_ANSWER)
    assert _files(out) == {}


async def test_a_copy_whose_pair_was_read_as_the_backend_stopped_is_not_written(rig, tmp_path):
    out = _out(tmp_path)
    # Shutdown closes the copies' thread; a read that was already under way still answers.
    rig.gloves._copy_thread.close()
    assert await _refused(rig.gloves.copy_out("Alex", str(out))) == (503, service.COPY_STOPPING)
    assert _files(out) == {}


# --- the routes --------------------------------------------------------------------------------------------------


def _decoded(answer: httpx.Response) -> tuple[str, str, bytes]:
    """A downloaded file as the route answers it: the hand, the name to save it under, and its bytes."""
    body = answer.json()
    assert sorted(body) == ["content", "name", "side"]
    return body["side"], body["name"], base64.b64decode(body["content"], validate=True)


async def test_the_download_route_answers_each_hands_bytes_as_they_are_stored_and_changes_nothing(rig, page):
    before = _files(rig.station.directory)
    for side, name in zip(("left", "right"), ALEX, strict=True):
        answer = await page.get(f"/api/gloves/files/{side}", params={"operator": "Alex"}, headers=AUTH)
        assert (answer.status_code, answer.headers["cache-control"]) == (200, "no-store")
        assert _decoded(answer) == (side, name, HELD[side])
    write_pair(rig.station.directory, "José", b"j left", b"j right")
    answer = await page.get("/api/gloves/files/right", params={"operator": "José"}, headers=AUTH)
    assert _decoded(answer) == ("right", "Jos.e9-_right.mcal", b"j right")
    assert {name: data for name, data in _files(rig.station.directory).items() if name in before} == before


async def test_the_download_route_needs_the_token_and_refuses_an_operator_without_a_pair(rig, page):
    for headers in ({}, {"X-Control-Token": "wrong"}):
        denied = await page.get("/api/gloves/files/left", params={"operator": "Alex"}, headers=headers)
        assert (denied.status_code, denied.json()) == (403, {"detail": "control token rejected"})
    missing = await page.get("/api/gloves/files/left", params={"operator": "Sam"}, headers=AUTH)
    assert (missing.status_code, missing.json()["detail"]) == (404, pairs.NOTHING_TO_TAKE.format(operator="Sam"))
    assert missing.json()["gloves"]["operator"] == "Sam" and "content" not in missing.json()
    nameless = await page.get("/api/gloves/files/left", headers=AUTH)
    assert (nameless.status_code, nameless.json()["detail"]) == (400, service.ENTER_OPERATOR)


async def test_the_download_route_reads_an_operator_and_a_hand_and_no_path_or_file_name(rig, page, tmp_path):
    secret = tmp_path / "secret.mcal"
    secret.write_bytes(b"not an operator's file")
    (rig.station.directory / "Sam_left.mcal").write_bytes(b"sam left")
    # Whatever else a request says, it is answered for its operator and its hand alone.
    extra = {"operator": "Alex", "path": str(secret), "name": "Sam_left.mcal", "file": str(secret), "folder": "/"}
    answer = await page.get("/api/gloves/files/left", params=extra, headers=AUTH)
    assert _decoded(answer) == ("left", ALEX[0], HELD["left"])
    # A hand that is not one, a file's name among them, is refused; a path for a name is a name without a pair.
    for side in ("both", "Sam_left.mcal", "..secret.mcal", "left.mcal"):
        wrong = await page.get(f"/api/gloves/files/{side}", params={"operator": "Alex"}, headers=AUTH)
        assert (wrong.status_code, wrong.json()["detail"]) == (400, service.WHICH_GLOVE)
    # A hand spelled as a path names no route at all.
    for side in ("..%2F..%2Fsecret.mcal", "left/../../secret.mcal"):
        wrong = await page.get(f"/api/gloves/files/{side}", params={"operator": "Alex"}, headers=AUTH)
        assert wrong.status_code == 404 and "content" not in wrong.json()
    for operator in (str(secret), "../gloves/Alex", "Alex_left.mcal", "Sam_left"):
        wrong = await page.get("/api/gloves/files/left", params={"operator": operator}, headers=AUTH)
        assert wrong.status_code in (400, 404) and "content" not in wrong.json()
    assert (await page.post("/api/gloves/files/left", json={"operator": "Alex"}, headers=AUTH)).status_code == 405


async def test_the_copy_route_writes_both_files_and_says_where_and_asks_before_it_replaces(rig, page, tmp_path):
    out = _out(tmp_path)
    body = {"operator": "Alex", "folder": str(out), "name": "elsewhere.mcal", "left": "x", "path": "/tmp"}
    written = await page.post("/api/gloves/files/copy", json=body, headers=AUTH)
    assert (written.status_code, written.headers["cache-control"]) == (200, "no-store")
    assert written.json() == {"folder": str(out.resolve()), "left": ALEX[0], "right": ALEX[1]}
    assert _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}
    (out / ALEX[0]).write_bytes(THERE["left"])
    (out / ALEX[1]).unlink()
    again = await page.post("/api/gloves/files/copy", json={"operator": "Alex", "folder": str(out)}, headers=AUTH)
    assert (again.status_code, again.json()["exists"]) == (409, ["left"])
    assert again.json()["detail"] == "a left file is for Alex already in that folder; nothing was replaced"
    assert again.json()["gloves"]["operator"] == "Alex" and _files(out) == {ALEX[0]: THERE["left"]}
    for said in ("true", 1):
        asked = {"operator": "Alex", "folder": str(out), "replace": said}
        assert (await page.post("/api/gloves/files/copy", json=asked, headers=AUTH)).status_code == 409
    replaced = await page.post(
        "/api/gloves/files/copy", json={"operator": "Alex", "folder": str(out), "replace": True}, headers=AUTH
    )
    assert replaced.status_code == 200 and _files(out) == {ALEX[0]: HELD["left"], ALEX[1]: HELD["right"]}


@pytest.mark.parametrize(
    ("folder", "status", "sentence"),
    [
        ("carry/there", 400, pairs.COPY_NEEDS_FOLDER),
        (None, 400, pairs.COPY_NEEDS_FOLDER),
        ("{tmp}/not-made", 409, pairs.COPY_NO_FOLDER),
        ("{tmp}/notes.txt", 409, pairs.COPY_NOT_A_FOLDER),
        ("{station}", 409, pairs.COPY_INTO_STATION),
        ("{recordings}/session_1", 409, pairs.COPY_INTO_RECORDINGS),
    ],
)
async def test_the_copy_route_refuses_a_folder_that_will_not_do_with_the_sentence_and_the_state(
    rig, page, tmp_path, folder, status, sentence
):
    (tmp_path / "notes.txt").write_bytes(b"notes")
    before = _files(rig.station.directory)
    if folder is not None:
        folder = folder.format(tmp=tmp_path, station=rig.station.directory, recordings=rig.recordings)
    body: dict[str, Any] = {"operator": "Alex", "folder": folder, "replace": True}
    refused = await page.post("/api/gloves/files/copy", json=body, headers=AUTH)
    assert (refused.status_code, refused.json()["detail"]) == (status, sentence)
    assert "exists" not in refused.json() and refused.json()["gloves"]["operator"] == "Alex"
    assert _files(rig.station.directory) == before and _files(rig.recordings / "session_1") == {}
    assert not (tmp_path / "not-made").exists()


async def test_the_copy_route_needs_the_token_and_refuses_during_a_calibration(rig, page, tmp_path):
    out = _out(tmp_path)
    body = {"operator": "Alex", "folder": str(out)}
    for headers in ({}, {"X-Control-Token": "wrong"}):
        denied = await page.post("/api/gloves/files/copy", json=body, headers=headers)
        assert (denied.status_code, denied.json()) == (403, {"detail": "control token rejected"})
    await _capturing(rig, None)
    await rig.gloves.start_calibration("Sam")
    busy = await page.post("/api/gloves/files/copy", json=body, headers=AUTH)
    assert (busy.status_code, busy.json()["detail"]) == (409, service.ALREADY_CALIBRATING)
    busy = await page.get("/api/gloves/files/left", params={"operator": "Alex"}, headers=AUTH)
    assert (busy.status_code, busy.json()["detail"]) == (409, service.ALREADY_CALIBRATING)
    assert _files(out) == {}


def test_the_two_routes_answer_nothing_before_startup_and_the_copy_route_bounds_its_body():
    unstarted, _ = _client(started=False)
    not_ready = (503, {"detail": "the gloves are not available yet"})
    answer = unstarted.get("/api/gloves/files/left?operator=Alex", headers=AUTH)
    assert (answer.status_code, answer.json()) == not_ready
    answer = unstarted.post("/api/gloves/files/copy", json={"operator": "Alex", "folder": "/tmp"}, headers=AUTH)
    assert (answer.status_code, answer.json()) == not_ready
    client, gloves = _client()
    oversized = {"operator": "Alex", "folder": "/" + "a" * 16 * 1024}
    assert client.post("/api/gloves/files/copy", json=oversized, headers=AUTH).status_code == 413
    assert client.post("/api/gloves/files/copy", content=b"not json", headers=AUTH).status_code == 400
    assert gloves.calls == []
