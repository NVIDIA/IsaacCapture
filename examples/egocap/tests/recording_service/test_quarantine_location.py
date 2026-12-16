# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A quarantine folder that cannot take a take is refused when a session opens, and never strands a take.

A take is quarantined by one rename out of its session, so the folder must be a plain directory on the file
system of the recordings. Each test puts something else in its place, before a session opens or while one is
open, and shows that recording is refused in a sentence that names no directory, that a recovery says why it
cannot finish, and that a discard still removes the take's own pending directory and nothing else.

Takes are built in the test (see synthetic.py) and recorded through the real service and the real backend.
"""

import errno
import os
from pathlib import Path

import pytest
from synthetic import changed, make_config, record, submit_all, take_samples, tree

from egocap.recording import episode_layout
from recording_service import ConfigurationError, Disposition, RecordingPhase, RecordingService, StateError

FROZEN = take_samples(frozen=True)


def _a_link(root: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "another_disk"
    elsewhere.mkdir(exist_ok=True)
    (root / "_quarantine").symlink_to(elsewhere, target_is_directory=True)


def _a_file(root: Path, _tmp_path: Path) -> None:
    (root / "_quarantine").write_text("not a folder")


@pytest.mark.parametrize(
    ("put", "problem"), [(_a_link, "is a link"), (_a_file, "is not a directory")], ids=["a link", "a file"]
)
async def test_no_session_is_opened_for_recording_where_a_bad_take_could_not_be_set_aside(
    tmp_path, own, put, problem
):
    root = tmp_path / "out"
    root.mkdir()
    put(root, tmp_path)
    before = sorted(p.name for p in root.iterdir())
    service = own(RecordingService(make_config(root, quarantine=True)))
    with pytest.raises(ConfigurationError) as refused:
        await service.open_session()
    assert str(refused.value) == (
        f"quarantine location {problem}: it must be a plain directory on the same file system as the recordings"
    )
    assert str(tmp_path) not in str(refused.value)
    # Refused before anything was made: no session directory, and the recorder can open once the folder is fixed.
    assert sorted(p.name for p in root.iterdir()) == before
    (root / "_quarantine").unlink()
    session = await service.open_session()
    assert (await record(service, FROZEN)).disposition is Disposition.QUARANTINED and session.session_path.is_dir()


async def test_a_quarantine_folder_on_another_file_system_is_refused_too(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    (root / "_quarantine").mkdir(parents=True)
    # Another file system cannot be mounted in a test, so the device the system reports is substituted.
    monkeypatch.setattr(episode_layout, "_device", lambda path: 7 if path.name == "_quarantine" else 1)
    service = own(RecordingService(make_config(root, quarantine=True)))
    with pytest.raises(ConfigurationError, match="quarantine location is on another file system"):
        await service.open_session()


async def test_a_station_that_does_not_quarantine_is_not_stopped_by_what_is_at_that_name(tmp_path, own):
    root = tmp_path / "out"
    root.mkdir()
    _a_file(root, tmp_path)
    service = own(RecordingService(make_config(root)))
    await service.open_session()
    assert (await record(service, FROZEN)).disposition is Disposition.KEPT  # kept in its session, flagged


async def test_a_folder_replaced_while_the_session_is_open_refuses_the_next_take_before_it_starts(tmp_path, own):
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root, quarantine=True)))
    await service.open_session()
    assert (await record(service, FROZEN)).disposition is Disposition.QUARANTINED
    (root / "_quarantine").rename(root / "_quarantine_moved")
    _a_link(root, tmp_path)
    before = tree(root)
    with pytest.raises(ConfigurationError, match="quarantine location is a link"):
        await service.start_episode("t", "op")
    assert tree(root) == before and service.snapshot().phase is RecordingPhase.IDLE
    # The same for this session's own folder inside a plain quarantine folder.
    (root / "_quarantine").unlink()
    (root / "_quarantine").mkdir()
    session_id = service.snapshot().session.session_id
    (root / "_quarantine" / session_id).symlink_to(tmp_path / "another_disk", target_is_directory=True)
    with pytest.raises(ConfigurationError, match="quarantine location is a link"):
        await service.start_episode("t", "op")


async def _a_bad_take_stopped_after_the_folder_went_bad(service, root, tmp_path, put):
    """Start a take, put something else where the quarantine folder goes, then stop it."""
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, FROZEN)
    put(root, tmp_path)
    stopped = await service.stop_episode(episode.episode_id)
    assert stopped.disposition is Disposition.RECOVERY_REQUIRED
    (pending,) = service.pending_episodes()
    assert (pending.storage_phase, pending.finalization) == ("CHECKED", "QUARANTINE")
    return episode.episode_id


@pytest.mark.parametrize(
    ("put", "problem"), [(_a_link, "is a link"), (_a_file, "is not a directory")], ids=["a link", "a file"]
)
async def test_a_take_whose_quarantine_folder_went_bad_says_why_on_recover_and_is_still_discarded(
    tmp_path, own, put, problem
):
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root, quarantine=True)))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    episode_id = await _a_bad_take_stopped_after_the_folder_went_bad(service, root, tmp_path, put)
    before = tree(root)
    with pytest.raises(StateError) as refused:
        await service.recover_episode(episode_id)
    assert f"cannot be set aside: the quarantine location {problem}" in str(refused.value)
    assert tree(root) == before
    discarded = await service.discard_pending(episode_id)
    assert discarded.disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session.session_id}/episode_1.pending/") for path in removed)
    assert added == set() and modified == {f"{session.session_id}/.recording/episode_1.json"}
    assert service.pending_episodes() == () and service.snapshot().phase is RecordingPhase.IDLE


async def test_after_a_restart_such_a_take_is_still_discarded_though_the_session_could_not_record(tmp_path, own):
    root = tmp_path / "out"
    first = RecordingService(make_config(root, quarantine=True))
    session = await first.open_session()
    episode_id = await _a_bad_take_stopped_after_the_folder_went_bad(first, root, tmp_path, _a_link)
    await first.close()
    # Reopening a session to resolve what it left is not refused: only recording into it is.
    restarted = own(RecordingService(make_config(root, quarantine=True)))
    await restarted.open_session(session.session_id)
    with pytest.raises(StateError, match="the quarantine location is a link"):
        await restarted.recover_episode(episode_id)
    assert (await restarted.discard_pending(episode_id)).disposition is Disposition.DISCARDED
    assert not (session.session_path / "episode_0.pending").exists()
    with pytest.raises(ConfigurationError, match="quarantine location is a link"):
        await restarted.start_episode("t", "op")
    assert list((tmp_path / "another_disk").iterdir()) == []


async def test_once_the_folder_is_put_right_the_same_take_is_recovered_into_it(tmp_path, own):
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root, quarantine=True)))
    session = await service.open_session()
    episode_id = await _a_bad_take_stopped_after_the_folder_went_bad(service, root, tmp_path, _a_file)
    (root / "_quarantine").unlink()
    recovered = await service.recover_episode(episode_id)
    assert recovered.disposition is Disposition.QUARANTINED
    assert recovered.quarantine_path == root / "_quarantine" / session.session_id / "episode_0"


async def test_a_take_whose_place_in_quarantine_is_held_by_something_else_is_not_overwritten_and_is_discardable(
    tmp_path, own
):
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root, quarantine=True)))
    session = await service.open_session()
    assert (await record(service, FROZEN)).disposition is Disposition.QUARANTINED
    in_the_way = root / "_quarantine" / session.session_id / "episode_1"
    in_the_way.mkdir()
    (in_the_way / "notes.txt").write_text("put here by hand")
    stopped = await record(service, FROZEN)
    assert stopped.disposition is Disposition.RECOVERY_REQUIRED
    again = await service.recover_episode(stopped.episode_id)
    assert again.disposition is Disposition.RECOVERY_REQUIRED  # it will not overwrite what is there
    before = tree(root)
    assert (await service.discard_pending(stopped.episode_id)).disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session.session_id}/episode_1.pending/") for path in removed)
    assert added == set() and modified == {f"{session.session_id}/.recording/episode_1.json"}
    assert (in_the_way / "notes.txt").read_text() == "put here by hand"


async def test_a_rename_the_file_system_refuses_leaves_the_take_recoverable_later_and_discardable_now(
    tmp_path, own, monkeypatch
):
    """The folder came to be on another file system after the session opened: a rename cannot cross to it."""
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root, quarantine=True)))
    session = await service.open_session()
    real_rename = os.rename

    def rename(source, target, *args, **kwargs):
        if Path(target).name == "episode_0" and "_quarantine" in Path(target).parts:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "rename", rename)
    stopped = await record(service, FROZEN)
    assert stopped.disposition is Disposition.RECOVERY_REQUIRED
    assert (await service.recover_episode(stopped.episode_id)).disposition is Disposition.RECOVERY_REQUIRED
    assert (session.session_path / "episode_0.pending" / "cam.mp4").is_file()  # nothing was copied or lost
    monkeypatch.setattr(os, "rename", real_rename)
    assert (await service.recover_episode(stopped.episode_id)).disposition is Disposition.QUARANTINED
