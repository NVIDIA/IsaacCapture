# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""No take ends where neither a recovery nor a discard resolves it, wherever the recorder stops or fails.

Finishing or discarding a take is a sequence of file-changing calls (rename, replace, mkdir, unlink, rmdir). Each
scenario here is run once to count those calls and then once per call, with the recorder stopped dead just before
that call: from then on nothing it does reaches the disk, which is what a killed process leaves behind. A new
recorder is then started on what is on disk, twice (on two copies): once trying a recovery first and then a
discard, once the other way round. After both commands the take must be resolved in either order, the session
must be able to record again, and nothing may have changed outside that take's own files.

A second run makes just that one call fail with an ordinary error and lets the recorder go on: its own failure
handling runs, and the same recorder is then asked to recover and to discard the take.

Takes are built in the test (see synthetic.py) and recorded through the real service and the real backend. They
are a fraction of a second long, with the limits of the checks set to match, because every scenario is repeated
once per file-changing call; what a scenario needs on disk before its operation is recorded once and copied.
"""

import contextlib
import dataclasses
import errno
import os
import shutil
from pathlib import Path

import pytest
from synthetic import CAPTURE, changed, make_config, submit_all, take_samples

import recording_service.native_recorder as native
from egocap.recording.dataset_check import CheckResult, Outcome, QualityReport
from egocap.recording.episode_layout import read_identity, read_manifest
from recording_service import Disposition, NumericSample, RecordingPhase, RecordingService, StateError

#: Short takes, and the checks' limits scaled down to them: a pose still for 0.2 s is frozen.
QUICK_CHECKS = dataclasses.replace(CAPTURE, freeze_seconds=0.2, duration_limits_s=(0.1, 600.0))
GOOD = take_samples(seconds=0.4)
FROZEN = take_samples(seconds=0.4, frozen=True)
STARVED = take_samples(seconds=0.4, camera_hole=0.25)
NO_CAMERA = [sample for sample in GOOD if isinstance(sample, NumericSample)]

_FILE_CHANGING = ("rename", "replace", "mkdir", "unlink", "rmdir")


class _Killed(BaseException):
    """Stands for the recorder's process dying: nothing that handles an ordinary failure may run."""


@contextlib.contextmanager
def _file_steps(stop_before: int | None = None, fail_only: int | None = None):
    """Count the file-changing calls made inside the block, and make one of them the last or a failed one.

    With ``stop_before`` the recorder is stopped dead: from the call with that number on, every file-changing
    call raises instead of running, so whatever cleanup or failure handling the recorder attempts afterwards
    leaves the disk as a kill would have. With ``fail_only`` just the call with that number fails, with an
    ordinary error, and everything after it runs.
    """
    real = {name: getattr(os, name) for name in _FILE_CHANGING}
    state = {"calls": 0, "killed_before": None}

    def counted(name):
        def call(*args, **kwargs):
            state["calls"] += 1
            where = f"{name}({Path(str(args[0])).name})"
            if stop_before is not None and state["calls"] >= stop_before:
                if state["killed_before"] is None:
                    state["killed_before"] = where
                raise _Killed(name)
            if state["calls"] == fail_only:
                state["killed_before"] = where
                raise OSError(errno.EIO, f"injected failure of {name}")
            return real[name](*args, **kwargs)

        return call

    for name in _FILE_CHANGING:
        setattr(os, name, counted(name))
    try:
        yield state
    finally:
        for name, function in real.items():
            setattr(os, name, function)


def _abandon(service: RecordingService) -> None:
    """What the system does when a recorder's process dies: the lock it held is released and its threads end."""
    if service._lock is not None:
        service._lock.release()
    for take in (service._take, *service._retained.values()):
        if take is not None:
            take.executor.shutdown(wait=False)


def _config(root: Path):
    return make_config(root, capture=QUICK_CHECKS, quarantine=True)


def _signatures(root: Path) -> dict[str, tuple[int, int]]:
    """Every file under ``root`` by relative path with its size and the time it was last written.

    A copy made by :func:`_reopen` keeps both, so a file that differs from the original's was written since. This
    is compared instead of the bytes because it is done several times per file-changing call. Lock files are left
    out: opening a session rewrites its own.
    """
    found = {}
    for path in root.rglob("*"):
        if path.is_file() and path.name != "session.lock":
            status = path.stat()
            found[path.relative_to(root).as_posix()] = (status.st_size, status.st_mtime_ns)
    return found


def _only_session(root: Path) -> str:
    (session,) = (entry.name for entry in root.iterdir() if entry.name.startswith("session_"))
    return session


async def _reopen(template: Path, root: Path) -> tuple[RecordingService, str]:
    """A recorder on a fresh copy of what the scenario needs on disk, with its one session open again."""
    shutil.copytree(template, root)
    service, session_id = RecordingService(_config(root)), _only_session(root)
    await service.open_session(session_id)
    return service, session_id


async def _start(service: RecordingService, samples) -> str:
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, samples)
    return episode.episode_id


# --- the scenarios ----------------------------------------------------------------------------------------
#
# Each has two parts. ``before`` records, once, what must be on disk before the operation: other takes that
# nothing under test may touch, and for a discard of a take left behind, that take. ``begin`` gets a recorder on
# a fresh copy of that and returns the take and the operation that is then stopped part-way.


async def _other_takes(root: Path, *, quarantined: bool = True) -> RecordingService:
    """A session that already holds a kept take and, unless told otherwise, a quarantined one.

    Nothing under test may touch them, and with the second the session's quarantine folder already exists.
    """
    service = RecordingService(_config(root))
    await service.open_session()
    wanted = [(GOOD, Disposition.KEPT)] + ([(FROZEN, Disposition.QUARANTINED)] if quarantined else [])
    for samples, expected in wanted:
        assert (await service.stop_episode(await _start(service, samples))).disposition is expected
    return service


async def _nothing_more(root: Path, _monkeypatch) -> None:
    await (await _other_takes(root)).close()


async def _no_quarantine_folder_yet(root: Path, _monkeypatch) -> None:
    await (await _other_takes(root, quarantined=False)).close()


def _left_pending(samples, left_as: str):
    """``before`` for a take left pending in the phase ``left_as``."""

    async def before(root: Path, monkeypatch) -> None:
        service = await _other_takes(root)
        with monkeypatch.context() as patched:
            if left_as == "WRITING":
                await service.interrupt_episode(await _start(service, samples), "the capture pipeline stopped")
            elif left_as == "REJECTED":
                # No camera frame at all fails the integrity check, which keeps the data.
                rejected = await service.stop_episode(await _start(service, samples))
                assert rejected.disposition is Disposition.REJECTED
            else:
                if left_as == "SEALED":
                    # A capture check that cannot run leaves the take sealed and unjudged.
                    failed = CheckResult(
                        "camera_min_fps:cam", Outcome.ERROR, ("camera_min_fps:cam could not run",)
                    )
                    report = QualityReport(Outcome.ERROR, failed.issues, (), (failed,))
                    patched.setattr(native, "check_capture_quality", lambda *_: report)
                else:
                    # The checks ran and recorded their intent; the step after them failed.
                    patched.setattr(
                        native, "write_episode_attributes", lambda *_: (_ for _ in ()).throw(OSError("io"))
                    )
                stopped = await service.stop_episode(await _start(service, samples))
                assert stopped.disposition is Disposition.RECOVERY_REQUIRED
        session_id = service.snapshot().session.session_id
        assert read_manifest(root / session_id / ".recording" / "episode_2.json").storage_phase == left_as
        await service.close()

    return before


def _stop(samples):
    """``begin``: record one more take; the operation is its stop."""

    async def begin(service: RecordingService, _session_id: str):
        episode_id = await _start(service, samples)
        return episode_id, lambda: service.stop_episode(episode_id)

    return begin


async def _start_a_take(service: RecordingService, session_id: str):
    """``begin``: the operation is the start of the next take, which is the third of its session."""
    return f"{session_id}/episode_2", lambda: service.start_episode("t", "op")


async def _discard_while_recording(service: RecordingService, _session_id: str):
    episode_id = await _start(service, GOOD)
    return episode_id, lambda: service.discard_episode(episode_id)


async def _discard_what_was_left(service: RecordingService, session_id: str):
    episode_id = f"{session_id}/episode_2"
    return episode_id, lambda: service.discard_pending(episode_id)


SCENARIOS = {
    "a take is started": (_nothing_more, _start_a_take),
    "a kept take is finished": (_nothing_more, _stop(GOOD)),
    "a rejected take's media is removed": (_nothing_more, _stop(STARVED)),
    "the first bad take of a session is quarantined": (_no_quarantine_folder_yet, _stop(FROZEN)),
    "a later bad take of a session is quarantined": (_nothing_more, _stop(FROZEN)),
    "the take being recorded is discarded": (_nothing_more, _discard_while_recording),
    "an interrupted take is discarded": (_left_pending(GOOD, "WRITING"), _discard_what_was_left),
    "a sealed take is discarded": (_left_pending(GOOD, "SEALED"), _discard_what_was_left),
    "a checked take that was to be kept is discarded": (_left_pending(GOOD, "CHECKED"), _discard_what_was_left),
    "a checked take that was to be quarantined is discarded": (
        _left_pending(FROZEN, "CHECKED"),
        _discard_what_was_left,
    ),
    "a take rejected for integrity is discarded": (_left_pending(NO_CAMERA, "REJECTED"), _discard_what_was_left),
}


# --- after the stop: a new recorder on what is on disk -------------------------------------------------------


def _waiting(service: RecordingService) -> set[str]:
    return {p.episode_id for p in (*service.pending_episodes(), *service.retained_rejections())}


async def _resolve(
    root: Path, session_id: str, episode_id: str, order: tuple[str, str], service: RecordingService | None = None
) -> tuple[list[str], list[str]]:
    """Try the two commands in ``order``; returns what each did, and the problems found.

    Without ``service`` a new recorder reopens the session, as after a restart; with one, the recorder that
    just failed is asked.
    """
    if service is None:
        service = RecordingService(_config(root))
        await service.open_session(session_id)
    index = episode_id.split("/")[1]
    notes, problems = [], []
    try:
        for command in order:
            if episode_id not in _waiting(service):
                break
            act = service.recover_episode if command == "recover" else service.discard_pending
            try:
                notes.append(f"{command}: {(await act(episode_id)).disposition.name}")
            except StateError as exc:
                notes.append(f"{command}: refused ({str(exc)[:60]})")
        pending_dir = root / session_id / f"{index}.pending"
        if service.pending_episodes():
            problems.append("the take is still pending after both commands")
        elif service.snapshot().phase is not RecordingPhase.IDLE:
            problems.append(f"the recorder is left {service.snapshot().phase.name}")
        # Nothing of an interrupted quarantine claim may stay in the sidecar once the take is resolved.
        if (root / session_id / ".recording" / "quarantine_claim").exists():
            problems.append("a claim directory is left in the sidecar")
        record_file = root / session_id / ".recording" / f"{index}.json"
        if not record_file.exists():
            # Stopped before the take had a record: then it must have left no directory either.
            if pending_dir.exists():
                problems.append("a pending directory is left that no record accounts for")
            return notes, problems
        manifest = read_manifest(record_file)
        # What the record says became of the take must be what is on disk.
        published = {
            "FINALIZED": root / session_id / index,
            "QUARANTINED": root / "_quarantine" / session_id / index,
        }.get(manifest.storage_phase)
        if published is not None and read_identity(published) != episode_id:
            problems.append(f"the record says {manifest.storage_phase} and the take is not there")
        if manifest.storage_phase == "DISCARDED" and pending_dir.exists():
            problems.append("the record says DISCARDED and the pending directory is still there")
        if manifest.storage_phase == "REJECTED" and manifest.finalization == "REMOVE" and pending_dir.exists():
            problems.append("the record says the media was removed and the pending directory is still there")
    finally:
        closed = await service.close()
        if not closed.released:
            problems.append("the recorder did not release the session")
    return notes, problems


def _outside_the_take(before: dict, after: dict, session_id: str, episode_id: str) -> set[str]:
    """Every changed path that is not one of the take's own: its directories, its record, its quarantine folder."""
    index = episode_id.split("/")[1]
    own = (
        f"{session_id}/{index}.pending/",
        f"{session_id}/{index}/",
        f"{session_id}/.recording/{index}.",
        f"_quarantine/{session_id}/{index}/",
        f"_quarantine/{session_id}/zarr.",  # the folder's stamp and totals
        f"_quarantine/{session_id}/config.",  # the session's frozen configuration, copied once
        f"{session_id}/errors.jsonl",  # the session's failure log, which gains the take's line when it is refused
    )
    removed, added, modified = changed(before, after)
    return {path for path in removed | added | modified if not path.startswith(own)}


@pytest.mark.parametrize("name", SCENARIOS)
async def test_stopped_before_any_file_changing_call_the_take_is_still_resolved_and_nothing_else_changes(
    tmp_path, monkeypatch, name
):
    before, begin = SCENARIOS[name]
    template = tmp_path / "template"
    await before(template, monkeypatch)
    untouched = _signatures(template)
    # Once without a stop, to count the calls of this scenario.
    service, session_id = await _reopen(template, tmp_path / "count")
    _episode, operation = await begin(service, session_id)
    with _file_steps() as counted:
        await operation()
    await service.close()
    assert counted["calls"] > 3, "the operation changed no file: nothing was tested"
    problems = []
    for step in range(1, counted["calls"] + 1):
        root, copy = tmp_path / f"step{step}", tmp_path / f"step{step}-discard-first"
        service, session_id = await _reopen(template, root)
        episode_id, operation = await begin(service, session_id)
        with _file_steps(stop_before=step) as stopped, pytest.raises(_Killed):
            await operation()
        _abandon(service)
        shutil.copytree(root, copy)
        for where, order in ((root, ("recover", "discard")), (copy, ("discard", "recover"))):
            notes, found = await _resolve(where, session_id, episode_id, order)
            touched = _outside_the_take(untouched, _signatures(where), session_id, episode_id)
            if touched:
                found.append(f"files changed outside the take: {sorted(touched)}")
            if found:
                stopped_at = f"stopped before call {step}, {stopped['killed_before']}, {order[0]} first"
                problems.append(f"{stopped_at}: {found} after {notes}")
    assert problems == [], "\n".join(problems)


#: The operations named for a failure that is not a kill: the first bad take of a session, which creates the
#: session's quarantine folder, and every discard of a take found on disk.
FAILED_ONCE = (
    "the first bad take of a session is quarantined",
    "an interrupted take is discarded",
    "a sealed take is discarded",
    "a checked take that was to be kept is discarded",
    "a checked take that was to be quarantined is discarded",
    "a take rejected for integrity is discarded",
)


@pytest.mark.parametrize("name", FAILED_ONCE)
async def test_one_failed_file_changing_call_never_leaves_a_take_the_same_recorder_cannot_resolve(
    tmp_path, monkeypatch, name
):
    before, begin = SCENARIOS[name]
    template = tmp_path / "template"
    await before(template, monkeypatch)
    untouched = _signatures(template)
    service, session_id = await _reopen(template, tmp_path / "count")
    _episode, operation = await begin(service, session_id)
    with _file_steps() as counted:
        await operation()
    await service.close()
    problems = []
    for step in range(1, counted["calls"] + 1):
        root = tmp_path / f"step{step}"
        service, session_id = await _reopen(template, root)
        episode_id, operation = await begin(service, session_id)
        with _file_steps(fail_only=step) as failed:
            await operation()  # the recorder handles the failure itself: the take is finished or left pending
        notes, found = await _resolve(root, session_id, episode_id, ("recover", "discard"), service)
        touched = _outside_the_take(untouched, _signatures(root), session_id, episode_id)
        if touched:
            found.append(f"files changed outside the take: {sorted(touched)}")
        if found:
            problems.append(f"call {step} failed, {failed['killed_before']}: {found} after {notes}")
    assert problems == [], "\n".join(problems)
