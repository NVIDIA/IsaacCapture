# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A pair of calibration files made with the glove maker's own software and given to the backend: what is taken
for the two files, how they are put in place, what the service does with them, and the route a page sends them
to. The service and its route run against the production CaptureServer with mock acquisition; the bytes are
made up, and no real glove is involved.
"""

from __future__ import annotations

import asyncio
import base64
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from capture_server import protocol as p
from egocap_web import glove_pairs as pairs
from egocap_web import glove_service as service
from egocap_web.glove_routes import router
from egocap_web.glove_service import GloveRefusal
from tests.backend.glove_rig import Rig, write_pair
from tests.backend.test_glove_pairs import _catalog_of, _fold_case
from tests.backend.test_glove_routes import _client
from tests.backend.test_glove_service import _capturing, _report, _restarts
from tests.capture_server.calibration_helpers import start_station, stop_station

TOKEN = "the-control-token"
AUTH = {"X-Control-Token": TOKEN}
TAKE = "finish the take being recorded first"
GIVEN = {"left": b"made by the glove software, left", "right": b"made by the glove software, right"}
OLD = {"left": b"the left file there was", "right": b"the right file there was"}
ALEX = ("Alex_left.mcal", "Alex_right.mcal")


def _sent(data: bytes, name: str = "export.mcal") -> dict[str, str]:
    """One file as a page sends it: the name it had where it was chosen, and its bytes in base64."""
    return {"name": name, "content": base64.b64encode(data).decode("ascii")}


def _body(operator: str = "Alex", **changed: Any) -> dict[str, Any]:
    """The body of a request that gives a pair, with any field replaced; a field given as None is left out."""
    body = {"operator": operator, "left": _sent(GIVEN["left"]), "right": _sent(GIVEN["right"]), **changed}
    return {key: value for key, value in body.items() if value is not None}


def _files(folder: Path) -> dict[str, bytes]:
    """Every file of the folder, the working files of a save included."""
    return {entry.name: entry.read_bytes() for entry in folder.iterdir()} if folder.exists() else {}


@pytest.fixture(autouse=True)
def capture_settled_as_soon_as_it_runs(monkeypatch):
    """Have capture count as settled the moment it runs again, as the other glove tests do."""
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.0)


@pytest.fixture
async def rig(tmp_path, monkeypatch, unused_tcp_port):
    """A glove service on a running station whose calibration folder exists and is empty."""
    station = await start_station(tmp_path, monkeypatch, unused_tcp_port)
    station.directory.mkdir(parents=True, exist_ok=True)
    made = Rig(station)
    made.station = station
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


# --- what is taken for the two files -----------------------------------------------------------------------------


def test_the_two_files_are_taken_by_hand_whatever_they_were_called_where_they_were_chosen():
    left = _sent(GIVEN["left"], "../../etc/right hand.MCAL")
    right = _sent(GIVEN["right"], "C:\\exports\\Sam_left.mcal")
    assert pairs.given_files(left, right) == GIVEN


@pytest.mark.parametrize(
    ("change", "sentence"),
    [
        ({"right": None}, pairs.GIVEN_ONE_EACH),
        ({"left": "a name alone"}, pairs.GIVEN_ONE_EACH),
        ({"left": {"name": "export.mcal"}}, pairs.GIVEN_ONE_EACH),
        ({"right": {"name": 7, "content": "AAAA"}}, pairs.GIVEN_ONE_EACH),
        ({"left": _sent(GIVEN["left"], "export.txt")}, pairs.GIVEN_NOT_MCAL.format(side="left")),
        ({"right": _sent(GIVEN["right"], "mcal")}, pairs.GIVEN_NOT_MCAL.format(side="right")),
        ({"right": _sent(b"")}, pairs.GIVEN_EMPTY.format(side="right")),
        ({"left": {"name": "export.mcal", "content": "not base64!"}}, pairs.GIVEN_UNREADABLE.format(side="left")),
        ({"left": {"name": "export.mcal", "content": "é"}}, pairs.GIVEN_UNREADABLE.format(side="left")),
        ({"left": _sent(b"x" * (pairs.MAX_GIVEN_BYTES + 1))}, pairs.GIVEN_TOO_LARGE.format(side="left")),
        # Past the limit by a whole group of three bytes: told from the text's length, before it is decoded.
        ({"right": _sent(b"x" * (pairs.MAX_GIVEN_BYTES + 3))}, pairs.GIVEN_TOO_LARGE.format(side="right")),
        (
            {"left": {"name": "export.mcal", "content": "!" * (4 * pairs.MAX_GIVEN_BYTES)}},
            pairs.GIVEN_TOO_LARGE.format(side="left"),
        ),
    ],
)
def test_anything_but_one_nonempty_mcal_file_of_a_sane_size_for_each_hand_is_refused_in_words(change, sentence):
    body = _body(**change)
    with pytest.raises(pairs.SaveError) as refused:
        pairs.given_files(body.get("left"), body.get("right"))
    assert str(refused.value) == sentence


def test_the_page_refuses_a_file_by_the_same_limit_as_the_backend():
    page = (Path(__file__).parents[2] / "frontend" / "src" / "glovesApi.ts").read_text(encoding="utf-8")
    stated = re.search(r"^export const GLOVE_FILE_MAX_BYTES = ([0-9 *]+);$", page, re.MULTILINE)
    assert stated is not None
    assert math.prod(int(factor) for factor in stated[1].split("*")) == pairs.MAX_GIVEN_BYTES


def test_a_file_of_exactly_the_limit_is_taken():
    whole = b"x" * pairs.MAX_GIVEN_BYTES
    assert pairs.given_files(_sent(whole), _sent(whole)) == {"left": whole, "right": whole}


# --- how they are put in place -----------------------------------------------------------------------------------


def test_a_given_pair_is_stored_under_the_operators_names_and_the_catalog_then_selects_it(tmp_path):
    pair = pairs.pair_for("Alex")
    pairs.save_given(tmp_path, pair, GIVEN)
    assert _files(tmp_path) == {pair.left: GIVEN["left"], pair.right: GIVEN["right"]}
    choice = pairs.choose("Alex", _catalog_of(tmp_path), pairs.look(tmp_path, pair))
    assert choice.pair == pair and choice.problem is None


def test_a_given_pair_replaces_the_pair_there_was_and_touches_no_other_file(tmp_path):
    others = {"Sam_left.mcal": b"sam left", "Sam_right.mcal": b"sam right", "AlexLeft.mcal": b"read only"}
    for name, data in others.items():
        (tmp_path / name).write_bytes(data)
    write_pair(tmp_path, "Alex", OLD["left"], OLD["right"])
    # What an earlier attempt that died left behind is no obstacle.
    (tmp_path / ".Alex_left.mcal.given").write_bytes(b"half a file")
    pairs.save_given(tmp_path, pairs.pair_for("Alex"), GIVEN)
    assert _files(tmp_path) == {**others, ALEX[0]: GIVEN["left"], ALEX[1]: GIVEN["right"]}


def test_a_name_written_by_its_numbers_is_stored_under_its_encoded_names(tmp_path):
    pairs.save_given(tmp_path, pairs.pair_for("José"), GIVEN)
    assert _files(tmp_path) == {"Jos.e9-_left.mcal": GIVEN["left"], "Jos.e9-_right.mcal": GIVEN["right"]}


@pytest.mark.parametrize("step", ["_write_new", "_copy_new", "_rename"])
@pytest.mark.parametrize("had", [True, False])
def test_a_given_pair_that_cannot_be_put_in_place_leaves_the_pair_as_it_was_and_no_working_file(
    tmp_path, monkeypatch, step, had
):
    if had:
        write_pair(tmp_path, "Alex", OLD["left"], OLD["right"])
    before = _files(tmp_path)
    real, calls = getattr(pairs, step), []

    def failing(*args):
        calls.append(args)
        # The second call of each step is past the first file, so one file is written, copied or renamed.
        if len(calls) == 2:
            raise OSError("the disk is full")
        return real(*args)

    monkeypatch.setattr(pairs, step, failing)
    with pytest.raises(pairs.SaveError) as refused:
        pairs.save_given(tmp_path, pairs.pair_for("Alex"), GIVEN)
    assert str(refused.value) == pairs.GIVEN_NOT_SAVED.format(operator="Alex")
    assert "calibration finished" not in str(refused.value)
    assert _files(tmp_path) == before


def test_a_given_pair_that_cannot_be_undone_is_said_in_words_about_the_files_and_not_about_a_calibration(
    tmp_path, monkeypatch
):
    write_pair(tmp_path, "Alex", OLD["left"], OLD["right"])
    real, failing = pairs._rename, {ALEX[1]}

    def rename(source, destination):
        # The new right file cannot be placed, and the old one cannot be put back either.
        if Path(destination).name in failing:
            raise OSError(5, "input/output error")
        real(source, destination)

    monkeypatch.setattr(pairs, "_rename", rename)
    with pytest.raises(pairs.SaveError) as refused:
        pairs.save_given(tmp_path, pairs.pair_for("Alex"), GIVEN)
    assert str(refused.value) == (
        "saving the two files for Alex failed part-way and could not be undone; choose the two files and send "
        "them again"
    )
    # A save cut short before it that cannot be put right is said the same way; no working file stays behind.
    monkeypatch.setattr(pairs, "_rename", lambda source, destination: (_ for _ in ()).throw(OSError(30, "ro")))
    with pytest.raises(pairs.SaveError) as refused:
        pairs.save_given(tmp_path, pairs.pair_for("Alex"), GIVEN)
    assert str(refused.value) == pairs.GIVEN_NOT_UNDONE.format(operator="Alex")
    assert "calibrate" not in str(refused.value)
    assert [name for name in _files(tmp_path) if name.endswith(".given")] == []


def test_a_given_pair_is_refused_where_the_disk_would_open_another_operators_files(tmp_path, monkeypatch):
    write_pair(tmp_path, "alex", OLD["left"], OLD["right"])
    before = _files(tmp_path)
    _fold_case(monkeypatch, tmp_path)
    with pytest.raises(pairs.SaveError) as refused:
        pairs.save_given(tmp_path, pairs.pair_for("Alex"), GIVEN)
    assert str(refused.value) == f"{pairs.CASE_CLASH.format(operator='Alex')}; nothing was saved"
    assert _files(tmp_path) == before


def test_one_hand_alone_a_missing_folder_and_a_name_taken_by_a_folder_store_nothing(tmp_path):
    pair, refusal = pairs.pair_for("Alex"), pairs.GIVEN_NOT_SAVED.format(operator="Alex")
    for folder, files in ((tmp_path, {"left": GIVEN["left"]}), (tmp_path / "not there", GIVEN)):
        with pytest.raises(pairs.SaveError, match=refusal):
            pairs.save_given(folder, pair, files)
    (tmp_path / pair.right).mkdir()
    with pytest.raises(pairs.SaveError, match=refusal):
        pairs.save_given(tmp_path, pair, GIVEN)
    assert os.listdir(tmp_path) == [pair.right]


# --- the service -------------------------------------------------------------------------------------------------


async def test_a_given_pair_is_shown_as_found_and_loaded_when_its_operator_next_records(rig, monkeypatch):
    await _capturing(rig, "Sam")
    first, restarts = rig.session(), _restarts(rig, monkeypatch)
    assert await rig.gloves.use_files("Alex", _sent(GIVEN["left"]), _sent(GIVEN["right"])) == "Alex"
    assert _files(rig.station.directory) == {ALEX[0]: GIVEN["left"], ALEX[1]: GIVEN["right"]}
    # Shown to Alex's page as a pair to load; capture, which runs for Sam, is left alone.
    state = rig.gloves.state("Alex")
    assert (state["found"], state["problem"]) == (True, None)
    assert state["expected"] == {"left": ALEX[0], "right": ALEX[1]}
    assert rig.session() == first and restarts.asked == [] and rig.gloves.state()["in_use"] == "Sam"
    # Alex's next take loads it, exactly as a pair calibrated here.
    await rig.recording("Alex")
    assert rig.files() == ALEX and [note for note, _, _ in restarts.asked] == [service.RESTARTING_WITH]


async def test_a_given_pair_for_the_operator_in_use_who_had_none_is_loaded_at_once_between_takes(rig):
    await _capturing(rig)
    await rig.gloves.use_files("Alex", _sent(GIVEN["left"]), _sent(GIVEN["right"]))
    await rig.running()
    state = rig.gloves.state()
    assert rig.files() == ALEX and (state["found"], state["problem"], state["current"]) == (True, None, True)


async def test_a_given_pair_that_replaces_the_one_capture_runs_with_is_loaded_again_as_changed_files_are(
    rig, monkeypatch
):
    write_pair(rig.station.directory, "Alex", OLD["left"], OLD["right"])
    first = await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    await rig.gloves.use_files("Alex", _sent(GIVEN["left"]), _sent(GIVEN["right"]))
    await rig.running()
    assert _files(rig.station.directory) == {ALEX[0]: GIVEN["left"], ALEX[1]: GIVEN["right"]}
    assert rig.session() != first and rig.files() == ALEX and rig.rotations == 1
    assert [note for note, _, _ in restarts.asked] == [service.FILES_CHANGED]


async def test_a_glove_that_does_not_take_its_given_file_is_said_as_for_any_file(rig):
    await _capturing(rig)
    await rig.gloves.use_files("Alex", _sent(b"not a calibration at all"), _sent(GIVEN["right"]))
    await rig.running()
    # The backend stored the bytes without reading them; the glove's own report is what says they are no use.
    _report(rig, left=p.StatusReason.CALIBRATION_FAILED, right=p.StatusReason.NONE)
    refusal = pairs.HAND_REFUSED.format(side="left", name=ALEX[0])
    state = rig.gloves.state("Alex")
    assert state["hands"] == {"left": refusal, "right": None} and state["problem"] == refusal


async def test_given_files_are_refused_under_a_take_during_a_calibration_and_for_no_usable_name(rig):
    write_pair(rig.station.directory, "Alex", OLD["left"], OLD["right"])
    before = _files(rig.station.directory)
    await _capturing(rig)
    given = (_sent(GIVEN["left"]), _sent(GIVEN["right"]))

    async def refused(operator: Any = "Alex") -> tuple[int, str]:
        with pytest.raises(GloveRefusal) as refusal:
            await rig.gloves.use_files(operator, *given)
        return refusal.value.status, refusal.value.detail

    for blocked in (TAKE, "an interrupted take is waiting; recover or discard it on the recording page first"):
        rig.blocked = blocked
        assert await refused() == (409, blocked)
    rig.blocked = None
    assert await refused("  ") == (400, service.ENTER_OPERATOR)
    assert await refused("x" * 200) == (400, service.ENTER_OPERATOR)
    assert await refused("李" * 30) == (400, pairs.TOO_LONG.format(operator="李" * 30))
    await rig.gloves.start_calibration("Alex")
    assert await refused() == (409, service.ALREADY_CALIBRATING)
    assert await refused("Sam") == (409, service.ALREADY_CALIBRATING)
    assert _files(rig.station.directory) == before


async def test_a_take_that_was_past_its_own_checks_is_not_admitted_while_the_given_files_are_written(
    rig, monkeypatch
):
    write_pair(rig.station.directory, "Alex", OLD["left"], OLD["right"])
    await _capturing(rig)
    real, writing, release = pairs.save_given, threading.Event(), threading.Event()

    def held(*args):
        writing.set()
        release.wait(10.0)
        real(*args)

    monkeypatch.setattr(service, "save_given", held)
    # A take of the operator in use with nothing pending: its look at the folder is over and it took no lock.
    await rig.gloves.before_take("Alex")
    assert rig.gloves.take_gate("Alex") is None
    storing = asyncio.ensure_future(rig.gloves.use_files("Alex", _sent(GIVEN["left"]), _sent(GIVEN["right"])))
    await asyncio.to_thread(writing.wait, 10.0)
    # The recorder asks the gate next. Admitted now, the take's session would copy the pair during the write.
    assert rig.gloves.take_gate("Alex") == service.STORING_FILES
    assert service.STORING_FILES == (
        "glove calibration files are being stored for an operator; record again in a moment"
    )
    # A take that records with no glove opens a session that copies the pair all the same.
    assert rig.gloves.take_gate("Alex", ()) == service.STORING_FILES
    release.set()
    assert await storing == "Alex"
    assert rig.gloves.take_gate("Alex") != service.STORING_FILES
    await rig.recording("Alex")
    assert _files(rig.station.directory) == {ALEX[0]: GIVEN["left"], ALEX[1]: GIVEN["right"]}


async def test_the_gate_is_given_back_when_the_folder_refuses_or_does_not_take_the_given_files(rig, monkeypatch):
    await _capturing(rig)
    (rig.station.directory / ALEX[1]).mkdir()
    with pytest.raises(GloveRefusal):
        await rig.gloves.use_files("Alex", _sent(GIVEN["left"]), _sent(GIVEN["right"]))
    assert rig.gloves.take_gate("Alex") != service.STORING_FILES


async def test_a_given_pair_the_folder_cannot_take_is_refused_with_the_folders_sentence_and_changes_nothing(rig):
    await _capturing(rig)
    # Something that is no file has one of the pair's names, so the pair cannot be put in place.
    (rig.station.directory / ALEX[1]).mkdir()
    with pytest.raises(GloveRefusal) as refused:
        await rig.gloves.use_files("Alex", _sent(GIVEN["left"]), _sent(GIVEN["right"]))
    assert (refused.value.status, refused.value.detail) == (409, pairs.GIVEN_NOT_SAVED.format(operator="Alex"))
    assert os.listdir(rig.station.directory) == [ALEX[1]] and rig.gloves.state("Alex")["found"] is not True


async def test_a_backend_that_was_not_given_the_folder_takes_no_files(tmp_path, monkeypatch, unused_tcp_port):
    station = await start_station(tmp_path, monkeypatch, unused_tcp_port)
    rig = Rig(station, folder=None)
    try:
        with pytest.raises(GloveRefusal) as refused:
            await rig.gloves.use_files("Alex", _sent(GIVEN["left"]), _sent(GIVEN["right"]))
        assert (refused.value.status, refused.value.detail) == (409, service.NO_FOLDER_TO_SAVE)
    finally:
        await rig.close()
        await stop_station(station)


async def test_a_folder_that_does_not_answer_is_said_and_files_it_takes_late_are_noticed(rig, monkeypatch):
    await _capturing(rig)
    monkeypatch.setattr(service, "_FOLDER_SECONDS", 0.2)
    real, release = pairs.save_given, threading.Event()

    def slow(*args):
        release.wait(10.0)
        real(*args)

    monkeypatch.setattr(service, "save_given", slow)
    given = (_sent(GIVEN["left"]), _sent(GIVEN["right"]))
    with pytest.raises(GloveRefusal) as refused:
        await rig.gloves.use_files("Alex", *given)
    assert (refused.value.status, refused.value.detail) == (503, pairs.GIVEN_SLOW)
    # While the folder still holds that work, nothing more is sent after it.
    with pytest.raises(GloveRefusal) as refused:
        await rig.gloves.use_files("Alex", *given)
    assert (refused.value.status, refused.value.detail) == (503, pairs.GIVEN_NOT_SENT)
    release.set()

    async def loaded() -> bool:
        await rig.gloves.settle()
        return rig.monitor.snapshot().running and rig.files() == ALEX

    for _ in range(500):
        if await loaded():
            break
        await asyncio.sleep(0.02)
    assert rig.files() == ALEX and rig.gloves.state()["found"] is True


# --- the route ---------------------------------------------------------------------------------------------------


async def test_the_route_stores_both_files_under_the_operators_encoded_names_and_answers_with_the_state(rig, page):
    await _capturing(rig, None)
    # The names the files had are not used for anything but their extension, whatever path they spell.
    body = _body("José", left=_sent(GIVEN["left"], "../../Sam_right.mcal"), right=_sent(GIVEN["right"], "/x.MCAL"))
    stored = await page.post("/api/gloves/files", json=body, headers=AUTH)
    assert (stored.status_code, stored.headers["cache-control"]) == (200, "no-store")
    names = {"left": "Jos.e9-_left.mcal", "right": "Jos.e9-_right.mcal"}
    assert _files(rig.station.directory) == {names["left"]: GIVEN["left"], names["right"]: GIVEN["right"]}
    assert not any(rig.station.directory.parent.glob("**/Sam_right.mcal"))
    state = stored.json()
    assert (state["operator"], state["expected"], state["found"], state["problem"]) == ("José", names, True, None)
    assert state == (await page.get("/api/gloves?operator=José", headers=AUTH)).json()


async def test_the_route_replaces_a_pair_there_was_and_takes_files_up_to_the_limit(rig, page):
    await _capturing(rig, None)
    write_pair(rig.station.directory, "Alex", OLD["left"], OLD["right"])
    whole = b"\x00\xff" * (pairs.MAX_GIVEN_BYTES // 2)
    stored = await page.post("/api/gloves/files", json=_body(left=_sent(whole), right=_sent(whole)), headers=AUTH)
    assert stored.status_code == 200 and stored.json()["found"] is True
    assert _files(rig.station.directory) == {ALEX[0]: whole, ALEX[1]: whole}


@pytest.mark.parametrize(
    ("change", "status", "sentence"),
    [
        ({"right": None}, 400, pairs.GIVEN_ONE_EACH),
        ({"left": None}, 400, pairs.GIVEN_ONE_EACH),
        ({"left": _sent(GIVEN["left"], "left.mcal.txt")}, 400, pairs.GIVEN_NOT_MCAL.format(side="left")),
        ({"right": _sent(b"")}, 400, pairs.GIVEN_EMPTY.format(side="right")),
        (
            {"right": _sent(b"x" * (pairs.MAX_GIVEN_BYTES + 1))},
            400,
            pairs.GIVEN_TOO_LARGE.format(side="right"),
        ),
        ({"operator": None}, 400, service.ENTER_OPERATOR),
    ],
)
async def test_the_route_refuses_a_pair_that_is_not_one_with_the_sentence_and_the_state_and_stores_nothing(
    rig, page, change, status, sentence
):
    await _capturing(rig, None)
    write_pair(rig.station.directory, "Alex", OLD["left"], OLD["right"])
    before = _files(rig.station.directory)
    refused = await page.post("/api/gloves/files", json=_body(**change), headers=AUTH)
    assert (refused.status_code, refused.json()["detail"]) == (status, sentence)
    assert refused.json()["gloves"]["operator"] == _body(**change).get("operator")
    assert _files(rig.station.directory) == before


async def test_the_route_refuses_under_a_take_during_a_calibration_and_without_the_token(rig, page):
    await _capturing(rig, None)
    write_pair(rig.station.directory, "Alex", OLD["left"], OLD["right"])
    before = _files(rig.station.directory)
    for headers in ({}, {"X-Control-Token": "wrong"}):
        denied = await page.post("/api/gloves/files", json=_body(), headers=headers)
        assert (denied.status_code, denied.json()) == (403, {"detail": "control token rejected"})
    rig.blocked = TAKE
    busy = await page.post("/api/gloves/files", json=_body(), headers=AUTH)
    assert (busy.status_code, busy.json()["detail"]) == (409, TAKE)
    rig.blocked = None
    await rig.gloves.start_calibration("Sam")
    busy = await page.post("/api/gloves/files", json=_body(), headers=AUTH)
    assert (busy.status_code, busy.json()["detail"]) == (409, service.ALREADY_CALIBRATING)
    assert _files(rig.station.directory) == before


def test_the_route_reads_no_more_than_two_files_of_the_limit_and_nothing_before_startup():
    client, gloves = _client()
    oversized = {"operator": "Alex", "left": {"name": "a.mcal", "content": "A" * 3 * pairs.MAX_GIVEN_BYTES}}
    assert client.post("/api/gloves/files", json=oversized, headers=AUTH).status_code == 413
    assert client.post("/api/gloves/files", content=b"not json", headers=AUTH).status_code == 400
    assert gloves.calls == []
    unstarted, _ = _client(started=False)
    answer = unstarted.post("/api/gloves/files", json=_body(), headers=AUTH)
    assert (answer.status_code, answer.json()) == (503, {"detail": "the gloves are not available yet"})
