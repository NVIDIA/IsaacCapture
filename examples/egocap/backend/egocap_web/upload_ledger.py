# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What was uploaded, kept in upload's own files outside every recorded session.

One private JSON file per batch under the hidden ``.egocap/uploads/`` directory of the recording output. It
says, for each take and each time-aligned copy, whether it was uploaded, when, how many files and bytes, and the
digest of the list of its files; while one is part-way, which of its files are already sent. Nothing is written
into a session, so a recording that is copied or shared carries no trace of having been uploaded, and no record
here holds an address, a bucket or a folder. An uploaded take names the random revision of the settings that
were in force. Files sent part-way, and the files beside a batch's takes, name the destination they were sent to
by the settings' digest of it (``sent_to``), which is keyed with a random value kept elsewhere and confirms no
guess: what was sent to one destination is never counted for another. A batch whose own record was sent to the
storage (its takes are all there) keeps that record's digest under ``complete``, so that it is sent once.

A take is known here by its directory relative to the recording output, whatever it is called at the storage.
A take or copy filed there under its task keeps that task's segment (``task``); a record without one is of a
take sent before takes were filed by task, which lies under its directory's name alone. When an uploaded take
is forgotten to be sent again, where it was sent is kept under ``earlier``: nothing here can remove that copy.
"""

from __future__ import annotations

import json
import logging
import stat
import threading
from pathlib import Path
from typing import Any

from .upload_settings import write_private_json

logger = logging.getLogger("isaaccapture.egocap.upload_ledger")

LEDGER_DIR = Path(".egocap") / "uploads"
LEDGER_SCHEMA = 1

#: The two things uploaded for a take, each with a record of its own: its data and its time-aligned copy.
TAKES, ALIGNED = SECTIONS = ("takes", "aligned")
UPLOADED = "uploaded"
PARTIAL = "partial"
#: Under this name a part-way take and a group's record keep the digest of the destination their files went to.
SENT_TO = "sent_to"
#: Under this name a batch keeps what was last sent as its own record at the storage: the one that says the
#: batch is complete there.
COMPLETE = "complete"
#: Under this name a take or copy keeps the segment its task filed it under at the storage.
TASK = "task"
#: Under this name a batch keeps where the takes and copies it forgot had been uploaded to.
EARLIER = "earlier"


def part_way(episode_id: str, done: dict[str, list[Any]], destination: str, task: str) -> dict[str, Any]:
    """The record of a take or copy that is part-way: ``done`` are its files already sent, by name with size,
    time and digest, ``destination`` is the digest of where they were sent, and ``task`` the segment they
    were filed under there."""
    return {"state": PARTIAL, "episode_id": episode_id, "done": done, SENT_TO: destination, TASK: task}


def sent_there(entry: dict[str, Any] | None, destination: str, task: str) -> dict[str, list[Any]]:
    """The files of a part-way take that were sent to ``destination`` under ``task``, from its record ``entry``.

    None of them when the record names another destination or another task, or no task as one written before
    takes were filed by task does: those files lie somewhere else. None either when it names no destination
    at all, as a record written before destinations were noted does: nothing says where its files lie.
    """
    if entry is None or not destination or entry.get(SENT_TO) != destination or entry.get(TASK) != task:
        return {}
    done = entry.get("done")
    return done if isinstance(done, dict) else {}


def _count(batch: dict[str, Any], location: str) -> int:
    """A take's count of changes in a batch's record; a damaged count reads as none."""
    count = batch["changes"].get(location, 0)
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def _keep_earlier(batch: dict[str, Any], name: str, entry: Any) -> None:
    """Note, in a batch's record, where a take or copy that is being forgotten had been uploaded whole: its
    destination and the task it was filed under. The storage keeps that copy, and the batch's own record
    says so when the take is sent again under another task. A part-way one left no take's record there."""
    if not isinstance(entry, dict) or entry.get("state") != UPLOADED:
        return
    sent = {SENT_TO: entry.get(SENT_TO), TASK: entry.get(TASK)}
    held = batch[EARLIER].get(name)
    sendings = held if isinstance(held, list) else []
    if sent not in sendings:
        batch[EARLIER][name] = [*sendings, sent]


class Ledger:
    """Reads and writes the batches' upload records. One thread writes; any thread may read."""

    def __init__(self, output_root: Path) -> None:
        """The records live under ``output_root``, beside the sessions and never inside one."""
        self._directory = output_root / LEDGER_DIR
        self._guard = threading.Lock()
        self._batches: dict[str, dict[str, Any]] = {}
        #: How often each batch's record changed in this run, and how often a take that was recorded as
        #: uploaded was forgotten: what a reader keeps beside something it worked out from the record.
        self._versions: dict[str, int] = {}
        self._unlisted: dict[str, int] = {}
        #: The batches whose record in memory says a take goes again and could not be written: see
        #: :meth:`write_unsaved`.
        self._unsaved: set[str] = set()

    def _path(self, session_id: str) -> Path:
        """The record file of one batch."""
        return self._directory / f"{session_id}.json"

    def _batch(self, session_id: str) -> dict[str, Any]:
        """One batch's record, read once and then kept. A missing or damaged file is an empty record: its
        takes are then sent again, which a storage takes as the same objects written twice."""
        found = self._batches.get(session_id)
        if found is None:
            stored: Any = None
            try:
                stored = json.loads(self._path(session_id).read_text(encoding="utf-8"))
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as error:
                logger.warning(
                    "an upload record could not be read (%s); its batch is sent again", type(error).__name__
                )
            usable = isinstance(stored, dict) and stored.get("schema") == LEDGER_SCHEMA
            found = stored if usable else {"schema": LEDGER_SCHEMA, "session_id": session_id}
            for section in (*SECTIONS, "groups", "changes", EARLIER):
                if not isinstance(found.get(section), dict):
                    found[section] = {}
            self._batches[session_id] = found
        return found

    def version(self, session_id: str) -> int:
        """A number that is another after every change to a batch's record in this run: what was worked out
        from the record still holds while it is the same."""
        with self._guard:
            return self._versions.get(session_id, 0)

    def _changed(self, session_id: str) -> None:
        """Note that a batch's record changed. The guard is held by the caller."""
        self._versions[session_id] = self._versions.get(session_id, 0) + 1

    def uploaded(self, session_id: str, section: str) -> dict[str, dict[str, Any]]:
        """A copy of every record of a section that says uploaded whole, by location: also of a take whose
        data is no longer on this computer."""
        with self._guard:
            held = self._batch(session_id)[section]
            found = {
                location: entry
                for location, entry in held.items()
                if isinstance(entry, dict) and entry.get("state") == UPLOADED
            }
            return json.loads(json.dumps(found))

    def entry(self, session_id: str, section: str, location: str) -> dict[str, Any] | None:
        """A copy of what is recorded for one take (``TAKES``) or its aligned copy (``ALIGNED``), or None."""
        with self._guard:
            found = self._batch(session_id)[section].get(location)
            return json.loads(json.dumps(found)) if found is not None else None

    def is_uploaded(self, session_id: str, section: str, location: str) -> bool:
        """Whether the take, or its aligned copy, is recorded as uploaded whole."""
        with self._guard:
            found = self._batch(session_id)[section].get(location)
            return found is not None and found.get("state") == UPLOADED

    def uploaded_to(self, session_id: str, section: str, location: str, destination: str) -> bool:
        """Whether the take, or its aligned copy, is recorded as uploaded whole to ``destination``. Not when
        the record names another place, nor when it names none, as one written before places were noted."""
        with self._guard:
            found = self._batch(session_id)[section].get(location)
            there = found is not None and bool(destination) and found.get(SENT_TO) == destination
            return there and found.get("state") == UPLOADED

    def record(
        self, session_id: str, section: str, location: str, entry: dict[str, Any], save: bool = True
    ) -> None:
        """Replace what is recorded for one take or aligned copy; ``save`` False leaves the file for later,
        for progress that is noted more often than it is worth writing."""
        with self._guard:
            held = self._batch(session_id)[section]
            before = held.get(location)
            held[location] = entry
            self._changed(session_id)
            if save:
                self._save_or_undo(session_id, held, location, before)

    def changes(self, session_id: str, location: str) -> int:
        """How often a take's files were reported as rewritten so far (see :meth:`send_again`)."""
        with self._guard:
            return _count(self._batch(session_id), location)

    def record_uploaded(
        self, session_id: str, section: str, location: str, entry: dict[str, Any], changes_seen: int
    ) -> bool:
        """Record a take or copy as uploaded, unless its files were reported as rewritten since the sender
        read ``changes_seen``: what was sent is then no longer what is on disk, nothing is recorded, and False
        is returned. Asked and written under one lock, so a report cannot fall between the two."""
        with self._guard:
            batch = self._batch(session_id)
            if _count(batch, location) != changes_seen:
                return False
            before = batch[section].get(location)
            batch[section][location] = entry
            self._changed(session_id)
            self._save_or_undo(session_id, batch[section], location, before)
            return True

    def group(self, session_id: str, name: str, destination: str) -> dict[str, str]:
        """The digest of each file last sent for one group of a batch to ``destination``, by file name.

        Empty when the files were last sent to another destination, and when the record does not say where:
        one written before destinations were noted is the files' digests alone, and is not taken for any place.
        """
        with self._guard:
            held = self._batch(session_id)["groups"].get(name)
            if not isinstance(held, dict) or not destination or held.get(SENT_TO) != destination:
                return {}
            files = held.get("files")
            return dict(files) if isinstance(files, dict) else {}

    def group_sent(self, session_id: str, name: str, destination: str) -> bool:
        """Whether the files of one group of a batch are recorded as sent to ``destination``, a group that has
        no file among them: what :meth:`group` cannot tell from a group nothing was recorded for."""
        with self._guard:
            held = self._batch(session_id)["groups"].get(name)
            return isinstance(held, dict) and bool(destination) and held.get(SENT_TO) == destination

    def record_group(self, session_id: str, name: str, destination: str, digests: dict[str, str]) -> None:
        """Replace the digests of one group's files, as sent to ``destination``, and write the record."""
        with self._guard:
            held = self._batch(session_id)["groups"]
            before = held.get(name)
            held[name] = {SENT_TO: destination, "files": dict(digests)}
            self._changed(session_id)
            self._save_or_undo(session_id, held, name, before)

    def earlier(self, session_id: str, section: str, location: str, destination: str) -> list[Any]:
        """The task segments a take or copy was uploaded under to ``destination`` before it was forgotten to
        be sent again (see :meth:`send_again`), None among them for a sending from before takes were filed
        by task. Those copies are still at the storage unless a later sending went to the same name."""
        with self._guard:
            held = self._batch(session_id)[EARLIER].get(f"{section}:{location}")
            sendings = held if isinstance(held, list) else []
            return [
                sent.get(TASK)
                for sent in sendings
                if isinstance(sent, dict) and bool(destination) and sent.get(SENT_TO) == destination
            ]

    def left_behind(self, session_id: str, section: str, location: str, destination: str, task: str) -> None:
        """Note that a take or copy lies whole at ``destination`` under ``task`` although it is not recorded
        as uploaded: its own record reached the storage, and it goes again, maybe under another task.

        When the record cannot be written the note is kept in memory and the error is raised, as for
        :meth:`send_again`: the copy is at the storage, and a later run must be able to name it too."""
        with self._guard:
            batch = self._batch(session_id)
            name = f"{section}:{location}"
            before = batch[EARLIER].get(name)
            _keep_earlier(batch, name, {"state": UPLOADED, SENT_TO: destination, TASK: task})
            if batch[EARLIER].get(name) == before:
                return
            self._changed(session_id)
            # Kept in memory when it cannot be written, as :meth:`send_again` keeps its own: the copy is at
            # the storage whatever the disk says, and the write is tried again (:meth:`write_unsaved`).
            self._unsaved.add(session_id)
            self._save(session_id)

    def unlisted(self, session_id: str) -> int:
        """How often, in this run, a take or copy that was recorded as uploaded was forgotten because its
        files were reported as rewritten (see :meth:`send_again`)."""
        with self._guard:
            return self._unlisted.get(session_id, 0)

    def completed(self, session_id: str) -> dict[str, Any] | None:
        """What is recorded of the batch's own record as it was last sent to the storage, or None when none
        was sent, or none since a take it lists was last reported as rewritten."""
        with self._guard:
            found = self._batch(session_id).get(COMPLETE)
            return dict(found) if isinstance(found, dict) else None

    def record_completed(self, session_id: str, entry: dict[str, Any], unlisted_seen: int) -> bool:
        """Record that the batch's own record was sent, unless an uploaded take of the batch was forgotten
        since the sender read ``unlisted_seen`` (:meth:`unlisted`): what was sent then lists a take that goes
        again, nothing is recorded, and False is returned. Asked and written under one lock, as for a take."""
        with self._guard:
            batch = self._batch(session_id)
            if self._unlisted.get(session_id, 0) != unlisted_seen:
                return False
            before = batch.get(COMPLETE)
            batch[COMPLETE] = entry
            self._changed(session_id)
            self._save_or_undo(session_id, batch, COMPLETE, before)
            return True

    def save(self, session_id: str) -> None:
        """Write a batch's record now."""
        with self._guard:
            self._save(session_id)

    def _save_or_undo(self, session_id: str, held: dict[str, Any], name: str, before: Any) -> None:
        """Write a record after one of its entries changed. When it cannot be written the entry is put back,
        so that what is held in memory never says more than what is on disk."""
        try:
            self._save(session_id)
        except OSError:
            if before is None:
                del held[name]
            else:
                held[name] = before
            raise

    def _save(self, session_id: str) -> None:
        """Write one record whole, private to this login. The guard is held by the caller."""
        self._directory.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
        write_private_json(self._path(session_id), self._batches[session_id])
        # Whole, so whatever of it had not reached the disk has now.
        self._unsaved.discard(session_id)

    def write_unsaved(self) -> int:
        """Write the records that :meth:`send_again` or :meth:`left_behind` changed and could not write, and
        return how many still could not be. Until one lands, a restart would read back that its takes are
        uploaded and its batch complete: the worker asks every round."""
        with self._guard:
            for session_id in sorted(self._unsaved):
                try:
                    self._save(session_id)
                except OSError:
                    continue
            return len(self._unsaved)

    def send_again(self, session_id: str, locations: set[str]) -> int:
        """Forget that these takes and their aligned copies were uploaded, because their files changed since;
        returns how many records that dropped.

        Each take's count of changes is raised too, also when nothing was recorded for it yet: a take that is
        being sent at this moment is then not recorded as uploaded when its sending ends. The batch's own
        record is forgotten too when one of them was recorded as uploaded, so that it is sent again once
        that take is; a take it never listed costs no second sending of it.

        When the record cannot be written the change is kept in memory, unlike most other changes, and the
        error is raised: the takes are sent again by this run, and the write is tried again
        (:meth:`write_unsaved`) so that a later run sends them again too.
        """
        with self._guard:
            batch = self._batch(session_id)
            forgotten = []
            for section in SECTIONS:
                for location in sorted(locations):
                    entry = batch[section].pop(location, None)
                    forgotten.append(entry)
                    _keep_earlier(batch, f"{section}:{location}", entry)
            dropped = sum(entry is not None for entry in forgotten)
            for location in locations:
                batch["changes"][location] = _count(batch, location) + 1
            self._changed(session_id)
            if any(isinstance(entry, dict) and entry.get("state") == UPLOADED for entry in forgotten):
                # What the storage holds as the batch's record lists such a take as it was.
                batch.pop(COMPLETE, None)
                self._unlisted[session_id] = self._unlisted.get(session_id, 0) + 1
            # Marked first and cleared by the write itself, so a write that fails leaves it marked.
            self._unsaved.add(session_id)
            self._save(session_id)
            return dropped
