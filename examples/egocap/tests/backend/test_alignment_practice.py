# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take recorded in a practice batch is never time-aligned, and reads as not needed wherever it is listed."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from egocap_web import alignment_state, auto_align
from egocap_web.alignment_state import ALIGNED, NOT_NEEDED, PRACTICE, WAITING, note_failure, refused_marker
from egocap_web.auto_align import AlignAgainRefused, AutoAligner
from tests.backend import test_auto_align
from tests.backend.test_alignment_again import AUTH, SESSION, _client
from tests.backend.test_alignment_state import _files, _state
from tests.backend.test_alignment_switch import _Switch
from tests.backend.test_auto_align import _result, _stub_calls, _until, _write_session_manifest

#: The stand-in for the aligner's tool, and the log of what it was run with: the worker's own tests' fixture.
stub_tool = test_auto_align.stub_tool

#: What every listing says of a practice take: not needed, with the sentence, and nothing to ask for.
SAID = alignment_state.stated(NOT_NEEDED, PRACTICE)


def _aligner(root: Path, on: bool = True) -> AutoAligner:
    """An aligner over ``root`` whose switch was last read as ``on``."""
    aligner = AutoAligner(root, "head")
    aligner._on = on
    return aligner


def _kept(root: Path, session: str, index: int):
    """The result the recorder publishes for the kept take ``index`` of ``session``, as the aligner hears it."""
    return _result(index=index, session_id=session, final_path=root / session / f"episode_{index}")


def test_the_sentence_says_what_a_practice_take_is_and_offers_nothing():
    assert PRACTICE == "This take was recorded in a practice batch, and practice takes are not time-aligned."
    assert (SAID["state"], SAID["word"], SAID["reason"], SAID["again"]) == (
        "not_needed",
        "Not needed",
        PRACTICE,
        False,
    )
    # "Align again" answers such a take with that sentence.
    assert alignment_state.why_not_again(SAID) == PRACTICE


async def test_a_practice_take_is_not_queued_at_its_verdict_and_no_child_is_started_for_it(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "practice", 0, practice=True)
    _write_session_manifest(tmp_path, "real", 0)
    # The scan at a start finds only the real take.
    assert [job.session_id for job in AutoAligner(tmp_path, "head").scan()] == ["real"]
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: (tmp_path / "real_aligned" / "episode_0").is_dir())
    # The verdict of a practice take: told to the aligner like any kept take, and left alone by its own record.
    aligner.submit(_kept(tmp_path, "practice", 0))
    assert not aligner._queued and aligner._queue.empty()
    assert aligner.last_take_state("ep0") == SAID
    # A real take kept after it is aligned as ever, so the worker was running and had its chance.
    _write_session_manifest(tmp_path, "real", 1)
    aligner.submit(_kept(tmp_path, "real", 1))
    assert aligner.last_take_state("ep1")["state"] == WAITING
    await _until(lambda: (tmp_path / "real_aligned" / "episode_1").is_dir())
    await aligner.close(task, 30)
    assert len(_stub_calls(stub_tool)) == 2 and not (tmp_path / "practice_aligned").exists()
    assert _state(aligner, tmp_path, "practice", 0) == SAID


def test_a_record_that_cannot_be_read_at_the_verdict_leaves_the_take_to_the_worker(tmp_path):
    # Nothing says the take is practice, so it is queued; the aligner's child reads the same record and files it.
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_kept(tmp_path, "gone", 0))
    assert aligner._queued == {tmp_path / "gone" / "episode_0"}


async def test_switching_alignment_on_and_the_retries_leave_practice_takes_alone(tmp_path, stub_tool, monkeypatch):
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)
    # Practice takes as an earlier version could have left them: one untried, one whose attempt failed long
    # ago and would be due, one refused.
    for index in (0, 1, 2):
        _write_session_manifest(tmp_path, "practice", index, practice=True)
    note_failure(tmp_path / "practice" / "episode_1", alignment_state.STOPPED, now=1.0)
    refused_marker(tmp_path / "practice" / "episode_2").write_text("not aligned: head: times go backwards\n")
    before = _files(tmp_path)
    switch = _Switch(False)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    # What switching on queues, and what the timer finds due: nothing.
    assert aligner._backlog() == [] and aligner._due() == [] and not aligner._failed
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)
    assert aligner.on is False
    switch.on = True
    await aligner.settings_changed()
    assert aligner.on is True and aligner._queue.empty() and aligner._current is None
    # The last take the page shows, a practice take kept while the switch was off or on, reads the same
    # through every flip of the switch.
    aligner.submit(_kept(tmp_path, "practice", 0))
    for on in (False, True):
        switch.on = on
        await aligner.settings_changed()
        assert aligner.on is on and aligner.last_take_state("ep0") == SAID
    await asyncio.sleep(0.4)
    await aligner.close(task, 30)
    assert _stub_calls(stub_tool) == [] and not aligner._queued
    # Nothing was made and nothing was removed: the failure record and the marker are where they were.
    assert _files(tmp_path) == before


def test_a_practice_take_reads_as_not_needed_whatever_lies_beside_it(tmp_path):
    _write_session_manifest(tmp_path, "practice", 0, practice=True)
    _write_session_manifest(tmp_path, "practice", 1, practice=True, aligned=True)
    _write_session_manifest(tmp_path, "practice", 2, practice=True)
    _write_session_manifest(tmp_path, "practice", 3, practice=True)
    _write_session_manifest(tmp_path, "practice", 4, practice=True, qualified=False)
    note_failure(tmp_path / "practice" / "episode_2", alignment_state.TOOK_TOO_LONG)
    refused_marker(tmp_path / "practice" / "episode_3").write_text("not aligned: head: times go backwards\n")
    before = _files(tmp_path)
    for on in (True, False):
        aligner = _aligner(tmp_path, on)
        # Untried, with a copy from before, failed, refused, without timing evidence: one answer.
        assert [_state(aligner, tmp_path, "practice", index) for index in range(5)] == [SAID] * 5
    # A real take beside a copy still reads aligned: the rule is the practice take's alone.
    _write_session_manifest(tmp_path, "real", 0, aligned=True)
    assert _state(AutoAligner(tmp_path, "head"), tmp_path, "real", 0)["state"] == ALIGNED
    assert alignment_state.kept_for_alignment(_manifest(tmp_path, "practice", 0)) is False
    assert alignment_state.kept_for_alignment(_manifest(tmp_path, "real", 0)) is True
    assert {name: data for name, data in _files(tmp_path).items() if name.startswith("practice")} == before


def _manifest(root: Path, session: str, index: int):
    from egocap.recording.episode_layout import manifest_path, read_manifest

    return read_manifest(manifest_path(root / session, index))


def _practice_day(root: Path) -> None:
    """Today's session, a practice batch: an untried take, one with a failed attempt, one refused, one with a
    copy from before."""
    for index, more in enumerate(({}, {}, {}, {"aligned": True})):
        _write_session_manifest(root, SESSION, index, practice=True, **more)
    config = "meta:\n  egocap_station_name: Bench A\nvideo_sources:\n- name: head\n"
    (root / SESSION / "config.yaml").write_text(config)
    note_failure(root / SESSION / "episode_1", alignment_state.TOOK_TOO_LONG)
    refused_marker(root / SESSION / "episode_2").write_text("not aligned: head: times go backwards\n")


@pytest.mark.parametrize("on", [True, False])
def test_the_days_report_lists_practice_takes_as_not_needed_and_counts_none_of_them(tmp_path, on):
    _practice_day(tmp_path)
    client = _client(tmp_path, _aligner(tmp_path, on))
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    episodes = report["sessions"][0]["episodes"]
    assert [episode["practice"] for episode in episodes] == [True] * 4
    assert [episode["alignment"] for episode in episodes] == [SAID] * 4
    # Neither a fault nor the switch's doing: no count holds them, with the switch on or off.
    assert (report["alignment"]["not_aligned"], report["alignment"]["note"]) == (0, None)
    assert report["alignment"]["switched_off"] == 0


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_align_again_is_refused_for_a_practice_take_in_a_plain_sentence(tmp_path, index):
    _practice_day(tmp_path)
    before = _files(tmp_path)
    # With the switch off too, where "Align now" would otherwise make a take's copy on request.
    for on in (True, False):
        aligner = _aligner(tmp_path, on)
        client = _client(tmp_path, aligner)
        reply = client.post(
            "/api/day-report/align", json={"episode_id": f"{SESSION}/episode_{index}"}, headers=AUTH
        )
        assert (reply.status_code, reply.json()) == (409, {"detail": PRACTICE})
        assert not aligner._queued and not aligner._asked
    # The marker and the failure record an earlier version left are not cleared by the asking.
    assert _files(tmp_path) == before


async def test_the_aligner_itself_refuses_to_be_asked_for_a_practice_take(tmp_path):
    _practice_day(tmp_path)
    aligner = AutoAligner(tmp_path, "head")
    with pytest.raises(AlignAgainRefused, match="practice takes are not time-aligned"):
        await aligner.align_again(SESSION, 2)
    assert refused_marker(tmp_path / SESSION / "episode_2").exists() and not aligner._queued
