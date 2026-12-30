# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A failed alignment is tried again by itself: after a doubling wait, a bounded number of times, no refusal."""

import asyncio
import logging
from pathlib import Path

import pytest

from egocap_web import alignment_state, auto_align
from egocap_web.alignment_state import FAILED, Failure, failure_record, next_try, note_failure, read_failure
from egocap_web.auto_align import AutoAligner
from tests.backend import test_auto_align
from tests.backend.test_alignment_state import _state
from tests.backend.test_auto_align import _result, _stub_calls, _until, _write_session_manifest

#: The stand-in for the aligner's tool, and the log of what it was run with: the worker's own tests' fixture.
stub_tool = test_auto_align.stub_tool


@pytest.fixture
def quick(monkeypatch):
    """Waits short enough to watch: the first retry after 0.1 s, and a look every 0.02 s."""
    monkeypatch.setattr(alignment_state, "RETRY_FIRST_WAIT_SECONDS", 0.1)
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)


def test_the_wait_doubles_with_each_failure_up_to_the_cap_and_ends_with_the_last_attempt():
    waits = [
        next_try(Failure("stopped", attempts, 1000.0)) for attempts in range(1, alignment_state.MAX_ATTEMPTS + 2)
    ]
    assert waits == [1060.0, 1120.0, 1240.0, 1480.0, 1900.0, None, None]
    # The fifth wait would be 960 s doubled from 60 s: the cap holds it at 900 s.
    assert alignment_state.RETRY_WAIT_CAP_SECONDS == 900.0 and waits[4] - 1000.0 == 900.0
    assert (alignment_state.RETRY_FIRST_WAIT_SECONDS, alignment_state.MAX_ATTEMPTS) == (60.0, 6)


def test_a_failed_take_says_when_it_is_tried_next_and_that_it_is_not_once_its_attempts_are_used_up(tmp_path):
    final = tmp_path / "s1" / "episode_0"
    note_failure(final, alignment_state.STOPPED, now=1_800_000_000.0)
    once = alignment_state.take_alignment(final, kept=True, index_source="head")
    assert once["note"].startswith("Tried once, last at ") and " Next try at " in once["note"]
    assert once["next_try_at"].startswith(("2027-01-15T", "2027-01-14T")) and once["attempts"] == 1
    for _ in range(alignment_state.MAX_ATTEMPTS - 1):
        note_failure(final, alignment_state.STOPPED, now=1_800_000_000.0)
    spent = alignment_state.take_alignment(final, kept=True, index_source="head")
    assert spent["next_try_at"] is None and spent["attempts"] == alignment_state.MAX_ATTEMPTS
    assert spent["note"].endswith(
        "It is not tried again until Align again is pressed or the backend is next started."
    )
    # Still a take someone can ask for.
    assert spent["state"] == FAILED and spent["again"] is True


async def test_a_take_that_failed_is_tried_again_by_itself_and_aligned_once_the_cause_is_gone(
    tmp_path,
    stub_tool,
    quick,
):
    _write_session_manifest(tmp_path, "flaky", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: len(_stub_calls(stub_tool)) >= 2)
    state = _state(aligner, tmp_path, "flaky", 0)
    assert (
        state["state"] in (FAILED, alignment_state.ALIGNING)
        and not (tmp_path / "flaky_aligned" / "episode_0").exists()
    )
    # Whatever made the tool fail is put right: no restart and nobody asking, the next try aligns the take.
    Path(str(stub_tool) + ".ok").write_text("")
    await _until(lambda: (tmp_path / "flaky_aligned" / "episode_0").is_dir())
    await _until(lambda: read_failure(tmp_path / "flaky" / "episode_0") is None)
    tried = len(_stub_calls(stub_tool))
    await asyncio.sleep(0.5)
    # Aligned, it is left alone.
    assert len(_stub_calls(stub_tool)) == tried
    assert _state(aligner, tmp_path, "flaky", 0)["state"] == alignment_state.ALIGNED
    await aligner.close(task, 30)


async def test_a_take_is_not_tried_before_its_wait_is_over(tmp_path, stub_tool, monkeypatch):
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)
    _write_session_manifest(tmp_path, "crash", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: read_failure(tmp_path / "crash" / "episode_0") is not None)
    await asyncio.sleep(0.5)
    # Twenty-five looks later the first wait of a minute still stands.
    assert len(_stub_calls(stub_tool)) == 1
    await aligner.close(task, 30)


async def test_the_tries_stop_at_the_maximum_and_the_take_stays_failed(tmp_path, stub_tool, quick, monkeypatch):
    monkeypatch.setattr(alignment_state, "MAX_ATTEMPTS", 3)
    monkeypatch.setattr(alignment_state, "RETRY_WAIT_CAP_SECONDS", 0.15)
    _write_session_manifest(tmp_path, "crash", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: (read_failure(tmp_path / "crash" / "episode_0") or Failure("", 0, 0)).attempts == 3)
    await asyncio.sleep(0.6)
    assert len(_stub_calls(stub_tool)) == 3
    state = _state(aligner, tmp_path, "crash", 0)
    assert (state["state"], state["attempts"], state["next_try_at"]) == (FAILED, 3, None)
    await aligner.close(task, 30)


async def test_a_refused_take_is_never_tried_again_by_itself(tmp_path, stub_tool, quick):
    _write_session_manifest(tmp_path, "bad", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: alignment_state.refused_marker(tmp_path / "bad" / "episode_0").exists())
    await asyncio.sleep(0.6)
    assert len(_stub_calls(stub_tool)) == 1 and aligner._failed == {}
    await aligner.close(task, 30)


async def test_a_take_that_fails_and_is_then_refused_is_no_longer_tried(tmp_path, stub_tool, quick):
    _write_session_manifest(tmp_path, "flaky", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: len(_stub_calls(stub_tool)) >= 1 and bool(aligner._failed))
    # Refused meanwhile, by a run by hand: the marker ends the retries at the next look.
    marker = alignment_state.refused_marker(tmp_path / "flaky" / "episode_0")
    marker.write_text("not aligned: head: times go backwards\n")
    await _until(lambda: aligner._failed == {} and not aligner._queued)
    tried = len(_stub_calls(stub_tool))
    await asyncio.sleep(0.4)
    assert len(_stub_calls(stub_tool)) == tried
    await aligner.close(task, 30)


async def test_a_failure_that_cannot_be_recorded_is_not_retried_without_a_count(
    tmp_path,
    stub_tool,
    quick,
    monkeypatch,
    caplog,
):
    def unwritable(final, kind, now=None):
        raise OSError(f"cannot write under {final}")

    monkeypatch.setattr(alignment_state, "note_failure", unwritable)
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "crash" / "episode_1"))
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.WARNING, logger=auto_align.logger.name):
        await _until(lambda: "could not be recorded" in caplog.text)
        await asyncio.sleep(0.4)
    # With no record nothing bounds the tries, so there are none until the next start.
    assert len(_stub_calls(stub_tool)) == 1 and aligner._failed == {}
    assert str(tmp_path) not in caplog.text.split("could not be recorded")[1]
    await aligner.close(task, 30)


async def test_a_record_removed_by_hand_asks_for_the_take_at_the_next_look(tmp_path, stub_tool, monkeypatch):
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)
    _write_session_manifest(tmp_path, "flaky", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: failure_record(tmp_path / "flaky" / "episode_0").exists())
    Path(str(stub_tool) + ".ok").write_text("")
    failure_record(tmp_path / "flaky" / "episode_0").unlink()
    await _until(lambda: (tmp_path / "flaky_aligned" / "episode_0").is_dir())
    await aligner.close(task, 30)


async def test_a_look_that_fails_is_logged_and_the_next_look_is_still_made(tmp_path, stub_tool, quick, caplog):
    _write_session_manifest(tmp_path, "flaky", 0)
    aligner = AutoAligner(tmp_path, "head")
    looks = []
    real = aligner._due

    def due():
        looks.append(1)
        if len(looks) == 1:
            raise OSError("disk unavailable")
        return real()

    aligner._due = due
    Path(str(stub_tool) + ".ok").write_text("")
    note_failure(tmp_path / "flaky" / "episode_0", alignment_state.STOPPED, now=0.0)
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.WARNING, logger=auto_align.logger.name):
        await _until(lambda: len(looks) >= 3)
    assert "the failed alignments could not be looked at: OSError" in caplog.text
    await aligner.close(task, 30)


@pytest.mark.parametrize(
    ("name", "kind"),
    [("unread", alignment_state.RECORD_UNREADABLE), ("newer", alignment_state.NEWER_SOFTWARE)],
)
async def test_a_failure_that_waiting_does_not_mend_is_not_tried_again_by_itself(
    tmp_path, stub_tool, quick, name, kind
):
    _write_session_manifest(tmp_path, name, 0)
    final = tmp_path / name / "episode_0"
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: read_failure(final) is not None)
    await asyncio.sleep(0.6)
    # Many looks and several waits later it was tried the once.
    assert len(_stub_calls(stub_tool)) == 1
    state = _state(aligner, tmp_path, name, 0)
    assert (state["state"], state["reason"]) == (FAILED, alignment_state.FAILURE_SENTENCES[kind])
    assert (state["attempts"], state["next_try_at"], state["again"]) == (1, None, True)
    assert state["note"].endswith(
        "It is not tried again until Align again is pressed or the backend is next started."
    )
    # An operator who asks gets another attempt.
    await aligner.align_again(name, 0)
    await _until(lambda: len(_stub_calls(stub_tool)) == 2)
    await aligner.close(task, 30)


def test_only_the_two_failures_waiting_does_not_mend_are_left_untried():
    assert alignment_state.NOT_RETRIED == {alignment_state.RECORD_UNREADABLE, alignment_state.NEWER_SOFTWARE}
    for kind in (alignment_state.TOOK_TOO_LONG, alignment_state.STOPPED, alignment_state.NOT_STARTED):
        assert (
            alignment_state.next_try(Failure(kind, 1, 100.0)) == 100.0 + alignment_state.RETRY_FIRST_WAIT_SECONDS
        )
    for kind in alignment_state.NOT_RETRIED:
        assert alignment_state.next_try(Failure(kind, 1, 100.0)) is None


def test_a_take_that_used_up_its_tries_and_is_queued_by_a_start_does_not_say_it_is_not_tried_again(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0)
    final = tmp_path / "s1" / "episode_0"
    for _ in range(alignment_state.MAX_ATTEMPTS):
        note_failure(final, alignment_state.STOPPED)
    aligner = AutoAligner(tmp_path, "head")
    assert _state(aligner, tmp_path, "s1", 0)["note"].endswith("or the backend is next started.")
    # A start tries every take without a copy once, whatever its count.
    for job in aligner.scan():
        aligner._enqueue(job)
    state = _state(aligner, tmp_path, "s1", 0)
    assert (state["state"], state["attempts"], state["next_try_at"]) == (
        FAILED,
        alignment_state.MAX_ATTEMPTS,
        None,
    )
    assert state["note"].endswith(". It is waiting to be tried again.") and "not tried again" not in state["note"]


def test_a_failed_take_never_names_a_next_try_that_is_already_past(tmp_path):
    final = tmp_path / "s1" / "episode_0"
    note_failure(final, alignment_state.STOPPED, now=1000.0)
    due = alignment_state.take_alignment(final, kept=True, index_source="head")
    # Its wait ended long ago and the worker's next look takes it: no time of day to wait for.
    assert due["next_try_at"] is None and "Next try at" not in due["note"]
    assert due["note"].endswith(". It is tried again in a moment.")
    # Queued, it waits its turn, and that is said whatever the switch says: someone asked for it.
    for on in (True, False):
        queued = alignment_state.take_alignment(
            final, kept=True, index_source="head", busy=alignment_state.WAITING, on=on
        )
        assert queued["next_try_at"] is None and queued["note"].endswith(". It is waiting to be tried again.")
