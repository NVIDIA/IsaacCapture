# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An alignment that hangs is stopped at its time limit: no process is left, the take fails, the queue moves."""

import asyncio
import logging
import os
from pathlib import Path

import pytest

from egocap_web import alignment_state, auto_align
from egocap_web.alignment_state import ALIGNED, FAILED
from egocap_web.auto_align import AutoAligner
from tests.backend import test_auto_align
from tests.backend.test_alignment_state import _files, _state
from tests.backend.test_auto_align import _result, _stub_calls, _until, _write_session_manifest

#: The stand-in for the aligner's tool, and the log of what it was run with: the worker's own tests' fixture.
stub_tool = test_auto_align.stub_tool


def _gone(pid: int) -> bool:
    """Whether no process has this id any more: ended and collected by the worker that started it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


async def _child(stub_log: Path) -> int:
    """The id of the stand-in tool's process, once it says it is running."""
    pid_file = Path(str(stub_log) + ".pid")
    await _until(lambda: pid_file.exists() and pid_file.read_text())
    return int(pid_file.read_text())


def test_the_limit_is_generous_and_grows_with_the_takes_recorded_length(tmp_path):
    final = tmp_path / "s1" / "episode_0"
    assert (auto_align.ALIGN_TIME_LIMIT_SECONDS, auto_align.ALIGN_SECONDS_PER_RECORDED_SECOND) == (600.0, 2.0)
    assert auto_align._Job("s1", 0, final).time_limit == 600.0
    assert auto_align._Job("s1", 0, final, duration_seconds=1800.0).time_limit == 600.0 + 3600.0
    # A length that is not one never shortens the limit.
    assert auto_align._Job("s1", 0, final, duration_seconds=-5.0).time_limit == 600.0
    # Nor does a damaged record's, which holds no number there.
    assert auto_align._Job("s1", 0, final, duration_seconds=None).time_limit == 600.0
    assert auto_align._Job("s1", 0, final, duration_seconds="long").time_limit == 600.0


def test_a_take_carries_its_length_from_the_recorder_and_from_its_record(tmp_path):
    aligner = AutoAligner(tmp_path, "head")
    # The recorder's result of the worker's own tests is one second long.
    aligner.submit(_result(index=1, final_path=tmp_path / "g" / "episode_1"))
    assert aligner._queue.get_nowait().time_limit == 600.0 + 2.0
    _write_session_manifest(tmp_path, "s1", 0, duration_seconds=45.0)
    (job,) = aligner.scan()
    assert job.duration_seconds == 45.0 and job.time_limit == 600.0 + 90.0


@pytest.mark.parametrize("name", ["hang", "stubborn"])
async def test_a_child_that_hangs_is_stopped_the_take_is_failed_and_the_next_take_is_aligned(
    tmp_path, stub_tool, monkeypatch, caplog, name
):
    """``hang`` ends when it is asked to; ``stubborn`` ignores the request and has to be killed."""
    monkeypatch.setattr(auto_align, "ALIGN_TIME_LIMIT_SECONDS", 0.5)
    monkeypatch.setattr(auto_align, "_TERMINATE_GRACE_SECONDS", 0.3)
    _write_session_manifest(tmp_path, name, 0)
    _write_session_manifest(tmp_path, "then_good", 0)
    recorded = _files(tmp_path / name)
    assert recorded  # the take holds files to compare
    # Another run's staging directory, there before the child started: not this child's to lose.
    others = tmp_path / f".{name}_aligned.staging-other"
    (others / "episode_9").mkdir(parents=True)

    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.WARNING, logger=auto_align.logger.name):
        pid = await _child(stub_tool)
        # And one that starts while the child runs: a tool run by hand on another take of the same group.
        by_hand = tmp_path / f".{name}_aligned.staging-{pid + 1}-byhand"
        (by_hand / "episode_7").mkdir(parents=True)
        # The queue moves on: the take behind the one that hung is aligned.
        await _until(lambda: (tmp_path / "then_good_aligned" / "episode_0").is_dir())
        # The copy appears with the child's last statement: the worker lets go of it a moment later.
        await _until(lambda: aligner._process is None and not aligner._queued)

    # No process is left behind, whether it ended when asked or had to be killed.
    assert _gone(pid) and aligner._process is None
    state = _state(aligner, tmp_path, name, 0)
    assert (state["state"], state["reason"]) == (FAILED, "Alignment took too long and was stopped.")
    assert state["attempts"] == 1 and state["again"] is True
    assert f"{name} episode 0 was not time-aligned: the aligner was stopped after its limit of 0 s" in caplog.text
    # Nothing of a copy: neither a published one nor the half the child had built.
    assert not (tmp_path / f"{name}_aligned" / "episode_0").exists()
    assert not list(tmp_path.glob(f".{name}_aligned.staging-{pid}-*"))
    assert (others / "episode_9").is_dir() and (by_hand / "episode_7").is_dir()
    # The recorded take is byte for byte what it was.
    assert _files(tmp_path / name) == recorded
    assert _state(aligner, tmp_path, "then_good", 0)["state"] == ALIGNED
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / name), str(tmp_path / "then_good")]
    await aligner.close(task, 30)


async def test_a_take_stopped_at_its_limit_is_tried_again_like_any_failure(tmp_path, stub_tool, monkeypatch):
    monkeypatch.setattr(auto_align, "ALIGN_TIME_LIMIT_SECONDS", 0.4)
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)
    monkeypatch.setattr(alignment_state, "RETRY_FIRST_WAIT_SECONDS", 0.05)
    _write_session_manifest(tmp_path, "hang", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: len(_stub_calls(stub_tool)) >= 2)
    await asyncio.wait_for(aligner.close(task, 0.1), 10)
    assert _gone(await _child(stub_tool))


async def test_a_shutdown_while_a_stubborn_child_is_being_stopped_still_leaves_no_process(
    tmp_path, stub_tool, monkeypatch
):
    monkeypatch.setattr(auto_align, "ALIGN_TIME_LIMIT_SECONDS", 0.3)
    # Long enough that the shutdown arrives while the worker waits for the child to end by itself.
    monkeypatch.setattr(auto_align, "_TERMINATE_GRACE_SECONDS", 60.0)
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "stubborn" / "episode_1"))
    task = asyncio.create_task(aligner.run())
    pid = await _child(stub_tool)
    await asyncio.sleep(0.8)
    assert not _gone(pid)  # asked to stop, it is still there
    await asyncio.wait_for(aligner.close(task, 0.1), 10)
    assert _gone(pid) and task.cancelled()


async def test_a_take_that_finishes_within_its_limit_is_aligned_as_before(tmp_path, stub_tool, monkeypatch):
    monkeypatch.setattr(auto_align, "ALIGN_TIME_LIMIT_SECONDS", 30.0)
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=2, final_path=tmp_path / "good" / "episode_2"))
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 30)
    assert (tmp_path / "good_aligned" / "episode_2").is_dir()
    assert not alignment_state.failure_record(tmp_path / "good" / "episode_2").exists()


async def test_a_limit_that_cannot_be_worked_out_starts_no_child(tmp_path, stub_tool, monkeypatch):
    def broken(_job):
        raise TypeError("no limit")

    monkeypatch.setattr(auto_align._Job, "time_limit", property(broken))
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "hang" / "episode_1"))
    task = asyncio.create_task(aligner.run())
    await _until(lambda: alignment_state.read_failure(tmp_path / "hang" / "episode_1") is not None)
    # No child was started, so none is left running with nobody to stop it.
    assert _stub_calls(stub_tool) == [] and aligner._process is None
    assert alignment_state.read_failure(tmp_path / "hang" / "episode_1").kind == alignment_state.NOT_STARTED
    await aligner.close(task, 5)


async def test_a_shutdown_that_finds_the_child_just_ended_still_stops_the_worker(tmp_path, monkeypatch):
    class _Ended:
        """A child that ended by itself in the moment the worker is cancelled: nothing is left to kill."""

        pid, returncode = 4242, None

        async def communicate(self):
            await asyncio.Event().wait()

        def kill(self):
            raise ProcessLookupError

        async def wait(self):
            return 0

    async def started(*_command, **_pipes):
        return _Ended()

    # No process is started: the worker is handed one that says what a child just ended says.
    monkeypatch.setattr(auto_align.asyncio, "create_subprocess_exec", started)
    final = tmp_path / "good" / "episode_1"
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=final))
    task = asyncio.create_task(aligner.run())
    await _until(lambda: aligner._process is not None)
    # Bounded here: a worker that took the missing child for a failed attempt would go on for ever.
    await asyncio.wait_for(aligner.close(task, 0.05), 5)
    assert task.cancelled() and aligner._process is None
    # And the take is not filed as failed for having been interrupted.
    assert alignment_state.read_failure(final) is None
