# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The lock of a recorded session's labels: one holder at a time, and one lock per directory on the disk."""

from __future__ import annotations

from egocap_web.session_locks import ALIGNER, CORRECTION, SessionLocks


def test_a_held_session_names_its_holder_and_is_free_again_once_given_back(tmp_path):
    locks = SessionLocks()
    session = tmp_path / "session"
    session.mkdir()
    assert locks.acquire(session, ALIGNER) is None
    assert locks.acquire(session, CORRECTION) == ALIGNER
    # Another session is another lock.
    other = tmp_path / "other"
    other.mkdir()
    assert locks.acquire(other, CORRECTION) is None
    locks.release(session)
    assert locks.acquire(session, CORRECTION) is None


def test_two_spellings_of_one_directory_are_one_lock(tmp_path):
    locks = SessionLocks()
    session = tmp_path / "session"
    session.mkdir()
    (tmp_path / "beside").mkdir()
    # The same directory by another path, as another letter case is on a disk that folds case.
    respelled = tmp_path / "beside" / ".." / "session"
    assert respelled != session and respelled.samefile(session)
    assert locks.acquire(session, ALIGNER) is None
    assert locks.acquire(respelled, CORRECTION) == ALIGNER
    locks.release(session)
    assert locks.acquire(respelled, CORRECTION) is None
    assert locks.acquire(session, ALIGNER) == CORRECTION


def test_a_lock_is_given_back_after_its_directory_was_renamed_or_removed(tmp_path):
    locks = SessionLocks()
    session = tmp_path / "session"
    session.mkdir()
    assert locks.acquire(session, ALIGNER) is None
    moved = session.rename(tmp_path / "moved")
    # The directory is held where it went, and is released under the path it was taken with.
    assert locks.acquire(moved, CORRECTION) == ALIGNER
    locks.release(session)
    assert locks.acquire(moved, CORRECTION) is None


def test_a_directory_that_is_not_there_is_locked_under_its_path(tmp_path):
    locks = SessionLocks()
    missing = tmp_path / "gone"
    assert locks.acquire(missing, ALIGNER) is None
    assert locks.acquire(missing, CORRECTION) == ALIGNER
    locks.release(missing)
    assert locks.acquire(missing, CORRECTION) is None


def test_giving_back_a_lock_that_was_never_taken_changes_nothing(tmp_path):
    locks = SessionLocks()
    session = tmp_path / "session"
    session.mkdir()
    assert locks.acquire(session, ALIGNER) is None
    locks.release(tmp_path / "never_taken")
    assert locks.acquire(session, CORRECTION) == ALIGNER
