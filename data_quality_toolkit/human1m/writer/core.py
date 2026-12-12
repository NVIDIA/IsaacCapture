# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shard, episode and frame handles of the Human-1M writer.

Every call returns immediately except ``end_shard`` (unless given ``on_complete``) and ``discard``. Worker threads
write rows, verify closed videos and publish, and one more delivers findings to ``on_validation``, so a slow
handler never delays a producer. Outcomes are reported through those findings; a refused input also raises.
``BlockingIOError`` from ``begin_frame`` is a capacity signal, not an error, and consumes nothing.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import logging
import math
import os
import queue
import re
import shutil
import threading
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .. import schema
from ..types import ShardConfig, ValidationFinding, VideoTiming, ViewGeometry
from . import checks, tables
from .checks import Issue, UsageError, WriterError
from .delivery import Dispatcher
from .validator import RULES, CapturePolicy, Validator, check_timing, level_rank
from .validator.rules import DEFAULT_LEVEL
from .validator.tracking import check_source_timing

logger = logging.getLogger("isaaccapture.human1m.writer")


class _Waiter:
    """A producer waiting for one frame's validation; ``failed`` records a finding that blocks publication."""

    __slots__ = ("event", "failed")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.failed = False


def _no_callback() -> None:
    """Completion target of a close that was not given ``on_complete``."""


def _admitted(method):
    """Run a public mutator under its shard's admission lock, so ``discard`` and ``end_shard`` never interleave
    with a call that already passed its state check. The lock is held only for the bounded state change;
    findings go to the handler's own thread and are never waited on."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        shard = self if isinstance(self, ShardWriter) else getattr(self, "shard", None) or self.episode.shard
        with shard._admit:
            return method(self, *args, **kwargs)

    return wrapper


#: Bound on frames that were begun but are not yet in a file. Internal: not part of the public API.
MAX_OPEN_ROWS = 256
_VIEW_ID = re.compile(re.escape(schema.IMAGE_PREFIX) + r"[A-Za-z0-9_]+")


def begin_shard(
    destination: str | Path,
    config: ShardConfig | Mapping[str, Any],
    *,
    validation_level: str = DEFAULT_LEVEL,
    on_validation: Callable[[ValidationFinding], None] | None = None,
) -> ShardWriter:
    """Reserve a new shard at ``destination`` and return its handle.

    Parameters
    ----------
    destination : str or path
        Final shard directory. It must not exist and its parent must be a writable directory. Staging lives in
        ``<destination>.partial`` until the shard is published by an atomic rename.
    config : ShardConfig or mapping
        Layout (``collection`` or ``packaging``), nominal ``fps``, the delivered ``views`` and optional
        ``vendor_id``, ``subtask_columns`` and ``calibration_features``. A mapping uses the same keys, with
        each view given as ``{"width": w, "height": h}``.
    validation_level : {"integrity", "capture", "audit"}, optional
        Fixed for the shard's life and cumulative. ``integrity`` (default) keeps the input, media and
        publication checks; ``capture`` adds recording-health rules; ``audit`` adds readback of the stored
        tables. See ``validator/README.md``.
    on_validation : callable, optional
        Called with one immutable :class:`~data_quality_toolkit.human1m.types.ValidationFinding` per finding,
        on a delivery thread of the writer, in raise order, until :meth:`ShardWriter.end_shard` or
        :meth:`ShardWriter.discard` returns. Keep it brief; do not call ``end_shard`` or ``discard`` from it.
        An exception it raises is logged and otherwise ignored.

    Returns
    -------
    ShardWriter

    Raises
    ------
    ValueError
        ``validation_level`` is not supported; nothing was created.
    WriterError
        The declaration or destination was refused; the matching finding was delivered first and nothing was
        created.
    """
    level_rank(validation_level)
    return ShardWriter(Path(destination), config, on_validation, validation_level)


def _config(raw: ShardConfig | Mapping[str, Any]) -> ShardConfig:
    """The documented mapping form, or an existing ``ShardConfig``; raises ``ValueError`` naming what is wrong."""
    if isinstance(raw, ShardConfig):
        return _snapshot(raw)
    if not isinstance(raw, Mapping):
        raise ValueError("config must be a mapping")
    views = raw.get("views")
    if not isinstance(views, Mapping):
        raise ValueError("config.views must be a mapping")
    geometry = {}
    for key, value in views.items():
        if isinstance(value, ViewGeometry):
            geometry[key] = value
        elif isinstance(value, Mapping) and {"width", "height"} <= set(value):
            geometry[key] = ViewGeometry(value["width"], value["height"])
        else:
            raise ValueError(f"view {key!r} needs width and height")
    return _snapshot(
        ShardConfig(
            layout=raw.get("layout"),  # type: ignore[arg-type]
            fps=raw.get("fps"),  # type: ignore[arg-type]
            views=geometry,
            vendor_id=raw.get("vendor_id"),
            subtask_columns=raw.get("subtask_columns", {}),
            calibration_features=raw.get("calibration_features", {}),
            capture_policy=raw.get("capture_policy"),
        )
    )


def _snapshot(config: ShardConfig) -> ShardConfig:
    """A copy that later changes to the caller's mappings cannot reach."""
    try:
        return dataclasses.replace(
            config,
            views=copy.deepcopy(config.views),
            subtask_columns=copy.deepcopy(config.subtask_columns),
            calibration_features=copy.deepcopy(config.calibration_features),
        )
    except Exception as error:  # noqa: BLE001 - an uncopyable declaration is a malformed one
        raise ValueError(f"config cannot be copied: {error}") from error


class ShardWriter:
    """Owns episode ordering, the shared tables and publication of one shard directory."""

    def __init__(
        self,
        destination: Path,
        config: ShardConfig | Mapping[str, Any],
        on_validation: Callable[[ValidationFinding], None] | None,
        validation_level: str = DEFAULT_LEVEL,
    ) -> None:
        self._findings = Dispatcher(on_validation)
        self.level = validation_level
        self._rank = level_rank(validation_level)
        self._lock = threading.Lock()
        self.destination = Path(os.path.abspath(destination))
        destination = self.destination
        self.max_open_rows = MAX_OPEN_ROWS
        self.failed = False
        self.published = False
        self._discarded = False
        self._cancelled = False
        self._close_done: threading.Event | None = None
        self._discard_done: threading.Event | None = None
        self._discard_error: Exception | None = None
        self._close_lock = threading.RLock()
        self._admit = threading.RLock()
        try:
            self._open_shard(config, destination)
        except BaseException:
            self._findings.stop()
            raise

    def _open_shard(self, config, destination: Path) -> None:
        try:
            self.config = _config(config)
        except ValueError as error:
            raise self._refuse("config.invalid", str(error), phase="declaration") from None
        self._check_config(self.config)
        self.validator = Validator(self, self.level, CapturePolicy.from_mapping(self.config.capture_policy))
        # Advisory: publication itself refuses a destination that appears later.
        if destination.exists():
            raise self._refuse("shard.destination", f"{destination} already exists", phase="declaration")
        self.staging = destination.with_name(destination.name + ".partial")
        if self.staging.exists():
            raise self._refuse("shard.staging", f"{self.staging} already exists", phase="declaration")
        if not destination.parent.is_dir():
            raise self._refuse(
                "shard.destination", f"{destination.parent} is not a directory", phase="declaration"
            )
        tables.require_dependencies()
        free = self.validator.free_gib(destination.parent)
        if free is not None and free < self.validator.policy.min_free_gib:
            raise self._refuse(
                "storage.free_space",
                f"{destination.parent} has {free:.3g} GiB free",
                phase="declaration",
                observed=round(free, 3),
                expected=self.validator.policy.min_free_gib,
                unit="GiB",
            )
        try:
            self.staging.mkdir()
            reserved = self.staging.lstat()
            self._staging_id = (reserved.st_dev, reserved.st_ino)
            # Names this handle's tree, so a retried discard never deletes a later reservation of the same path.
            # It sits in .rows, which publication removes.
            self._owner = uuid.uuid4().hex
            (self.staging / ".rows").mkdir()
            (self.staging / ".rows" / ".owner").write_text(self._owner)
        except OSError as error:
            raise self._refuse(
                "shard.staging",
                f"cannot reserve {self.staging.name}: {type(error).__name__}: {error}",
                phase="declaration",
            ) from None
        self.extra, self.declared = tables.calibration_columns(self.config.calibration_features)
        self.unwritten = 0
        self.episodes: list[EpisodeWriter] = []
        self._open: EpisodeWriter | None = None
        self._closed = False
        self._completer: threading.Thread | None = None
        self._waiters: dict[tuple[int, int], _Waiter] = {}
        self._tasks: queue.Queue = queue.Queue()
        self.sink = tables.ShardSink(self)
        self._verify_tasks: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="human1m-writer", daemon=True)
        self._verifier = threading.Thread(target=self._verify, name="human1m-verify", daemon=True)
        self._thread.start()
        self._verifier.start()
        self.validator.start()

    # -- findings ---------------------------------------------------------------------------------------------
    def emit(
        self,
        code: str,
        message: str,
        *,
        phase: str,
        severity: str = "error",
        effect: str | None = None,
        episode: EpisodeWriter | None = None,
        **where: Any,
    ) -> None:
        """Deliver one finding. A raising handler never affects files or the shard's outcome.

        An ``error`` defaults to ``input_rejected`` and a ``warning`` to ``continues``; ``publication_blocked``
        also marks the shard (and the episode) as not publishable."""
        rule = RULES.get(code)
        if rule is not None and rule.rank > self._rank:
            return
        if effect is None:
            effect = "continues" if severity == "warning" else "input_rejected"
        where.setdefault("rule_version", 1 if rule is None else rule.version)
        finding = ValidationFinding(
            destination=self.destination,
            code=code,
            severity=severity,  # type: ignore[arg-type]
            message=message,
            effect=effect,  # type: ignore[arg-type]
            phase=phase,  # type: ignore[arg-type]
            **{
                "episode_index": None if episode is None else episode.index,
                "episode_id": None if episode is None else episode.episode_id,
                **where,
            },
        )
        if effect == "publication_blocked":
            self.failed = True
            if episode is not None:
                episode.blocked = True
                if self._waiters and where.get("frame_index") is not None:
                    with self._lock:
                        waiter = self._waiters.get((episode.index, where["frame_index"]))
                    if waiter is not None:
                        waiter.failed = True
        self._findings.post(finding)

    def _await_deliveries(self) -> None:
        """Wait until every finding raised so far has been delivered and its handler has returned."""
        self._findings.drain()

    def emit_issue(self, issue: Issue, episode: EpisodeWriter | None = None) -> None:
        """Deliver a finding that a check produced without a location."""
        self.emit(
            issue.code,
            issue.message,
            phase=issue.phase,
            severity=issue.severity,
            effect=issue.effect,
            episode=episode,
            field=issue.field,
            video_id=issue.video_id,
            observed=issue.observed,
            expected=issue.expected,
            unit=issue.unit,
        )

    def _refuse(self, code: str, message: str, *, phase: str, **where: Any) -> WriterError:
        self.emit(code, message, phase=phase, **where)
        return WriterError(message)

    def _check_config(self, c: ShardConfig) -> None:
        def refuse(code: str, message: str, **where: Any) -> WriterError:
            return self._refuse(code, message, phase="declaration", **where)

        if c.layout not in schema.LAYOUTS:
            raise refuse("config.layout", f"layout must be one of {schema.LAYOUTS}")
        if not checks.is_int(c.fps) or c.fps <= 0:
            raise refuse(
                "config.fps",
                "fps must be a positive integer",
                field="config.fps",
                observed=c.fps if isinstance(c.fps, (int, float, str)) else None,
                expected="positive integer",
                unit="frames/s",
            )
        if not c.views:
            raise refuse("config.views", "at least one view must be declared")
        for key, geometry in c.views.items():
            if not isinstance(key, str) or not _VIEW_ID.fullmatch(key):
                raise refuse(
                    "config.views",
                    f"view {key!r} must be 'observation.images.' plus letters, digits and underscores",
                )
            if (
                not (checks.is_int(geometry.width) and checks.is_int(geometry.height))
                or min(geometry.width, geometry.height) <= 0
            ):
                raise refuse("config.views", f"view {key} needs positive integer dimensions")
        for code, problem in (
            (
                "config.calibration_features",
                tables.check_calibration_features(c.calibration_features, c.views),
            ),
            ("config.subtask_columns", tables.check_subtask_columns(c.subtask_columns)),
        ):
            if problem:
                raise refuse(code, problem)
        if c.layout == "packaging" and not c.vendor_id:
            raise refuse("config.vendor_id", "the packaging layout needs a vendor_id")
        if c.layout == "collection" and c.vendor_id:
            raise refuse("config.vendor_id", "vendor_id belongs to the packaging layout only")
        try:
            CapturePolicy.from_mapping(c.capture_policy)
        except ValueError as error:
            raise refuse("config.capture_policy", str(error)) from None

    # -- handles ----------------------------------------------------------------------------------------------
    @_admitted
    def begin_episode(self, metadata: Mapping[str, Any], calibration: Mapping[str, Any]) -> EpisodeWriter:
        """Open the next episode and return its handle.

        Parameters
        ----------
        metadata : mapping
            ``episode_id``, ``rig_id``, ``collector_id``, ``scene_id``, ``task``, ``scene``, ``environment``
            (``"<description> - <category>"``), ``country`` (uppercase ISO 3166-1 alpha-2), ``capture_privacy``
            (``public`` or ``private``) and, for the collection layout, ``task_diversity_id``. Pass an explicit
            ``None``
            for a value that is unavailable: it is stored as null and reported as a ``backfill.<field>``
            warning.
        calibration : mapping
            ``views``: for each declared view ``{"model", "parameter_names", "intrinsics"}`` (or ``None``), and
            ``extrinsics``: ``{"T_<i>_<j>": 4x4 rigid row-major matrix or None}``.

        Raises
        ------
        WriterError
            The values were refused (finding ``episode.metadata`` or ``episode.duplicate``); nothing was
            opened.
        UsageError
            The shard is closed or discarded.
        """
        if self._closed or self._cancelled:
            raise UsageError("the shard is closed")
        if self._open is not None:
            raise self._refuse(
                "episode.open", "end the open episode before beginning another", phase="declaration"
            )
        if not isinstance(metadata, Mapping):
            raise self._refuse("episode.metadata", "metadata must be a mapping", phase="declaration")
        issues, errors = checks.check_metadata(metadata, self.config.layout == "collection")
        try:
            calibration = copy.deepcopy(calibration)
        except Exception:  # noqa: BLE001 - an uncopyable value is a malformed calibration
            calibration = None
        cal_issues, cal_errors, cal_where = tables.check_calibration(calibration, self.config)
        eid = metadata.get("episode_id") if isinstance(metadata.get("episode_id"), str) else None
        if errors or cal_errors:
            raise self._refuse(
                "episode.metadata",
                "; ".join(errors + cal_errors),
                phase="declaration",
                episode_id=eid,
                **({} if errors else cal_where),
            )
        if metadata["episode_id"] in {e.episode_id for e in self.episodes}:
            raise self._refuse(
                "episode.duplicate",
                f"episode {metadata['episode_id']} already exists in this shard",
                phase="declaration",
                episode_id=eid,
            )
        episode = EpisodeWriter(self, len(self.episodes), dict(metadata), calibration)
        self.validator.episode_started(episode)
        for issue in (*issues, *cal_issues):
            self.emit_issue(issue, episode)
        self.episodes.append(episode)
        self._open = episode
        return episode

    def end_shard(
        self, on_complete: Callable[[], None] | None = None, *, wait_for_validation: bool | None = None
    ) -> bool:
        """Verify and publish the shard.

        All episodes must be ended first. The outcome is carried by findings (``effect`` is
        ``publication_blocked`` when the shard could not be published) and by the destination, which exists
        only when the shard was published. A blocked shard leaves ``<destination>.partial`` for
        :meth:`discard`.

        ``wait_for_validation`` chooses whether the call waits until the shard is published or failed, every
        rule has run and every finding has been delivered. Left at ``None`` it waits unless ``on_complete`` is
        given; ``False`` only closes admission and returns at once. ``on_complete()`` is called exactly once on
        a background thread after every accepted write, rule, finding handler and the publication or failure
        handling has finished; every finding, including a failure, is delivered before it, and none follows.
        Completion reports a terminal outcome, including failure; an exception from the callback is logged.
        Do not call ``end_shard`` or ``discard`` from a handler or ``on_complete``.

        Returns ``False`` only when it waited and the shard was not published as verified (a finding with
        effect ``publication_blocked``); otherwise ``True``, including when it did not wait.
        """
        self._refuse_on_writer_thread()
        if on_complete is not None and not callable(on_complete):
            raise UsageError("on_complete must be callable")
        wait = on_complete is None if wait_for_validation is None else bool(wait_for_validation)
        with self._close_lock:
            done = self._close_admission()
            self.validator.close_admission()
            if on_complete is None and wait:
                self._finish(done)
                return self.published and not self.failed
        if on_complete is None:
            on_complete = _no_callback
        self._completer = threading.Thread(
            target=self._complete, args=(done, on_complete), name="human1m-complete", daemon=True
        )
        self._completer.start()
        if wait:
            self._completer.join()
            return self.published and not self.failed
        return True

    def _finish(self, done: threading.Event) -> None:
        """Wait for the close request to settle, then stop every helper and deliver every finding."""
        done.wait()
        self._thread.join()
        self._verifier.join()
        self.validator.stop()
        self._await_deliveries()
        if self.published:  # a blocked shard can still raise a finding from discard()
            self._findings.stop()

    def _complete(self, done: threading.Event, on_complete: Callable[[], None]) -> None:
        try:
            self._finish(done)
        except BaseException:  # noqa: BLE001 - completion is always signaled
            logger.exception("shard completion wait failed")
        try:
            on_complete()
        except BaseException:  # noqa: BLE001 - an application callback cannot end the completion thread badly
            logger.exception("on_complete raised")

    def _frame_validated(self, episode_index: int, frame_index: int) -> None:
        """Signal a producer that asked to wait for this frame's validation."""
        if self._waiters:
            with self._lock:
                waiter = self._waiters.pop((episode_index, frame_index), None)
            if waiter is not None:
                waiter.event.set()

    def _frame_failed(self, episode_index: int, frame_index: int) -> None:
        """Mark a waiting producer's frame as not stored (its batch failed to write)."""
        if self._waiters:
            with self._lock:
                waiter = self._waiters.get((episode_index, frame_index))
            if waiter is not None:
                waiter.failed = True

    def _release_waiters(self) -> None:
        with self._lock:
            waiters, self._waiters = list(self._waiters.values()), {}
        for waiter in waiters:
            waiter.event.set()

    def _wait_for(self, event: threading.Event) -> bool:
        """Block until ``event`` is set, then until every finding raised so far was delivered.

        False when the shard was discarded first, so nothing was validated."""
        self._refuse_on_writer_thread()
        while not event.wait(0.1):
            if self._cancelled:
                return False
        self._await_deliveries()
        return not self._cancelled

    def _refuse_on_writer_thread(self) -> None:
        own = (self._thread, self._verifier, self._findings.thread, getattr(self, "_completer", None))
        if threading.current_thread() in own:
            raise UsageError("shutdown cannot be requested from a handler or on_complete; signal another thread")

    @_admitted
    def _close_admission(self) -> threading.Event:
        """Stop admission and queue the shard close; the caller waits for the returned event."""
        if self._closed or self._cancelled:
            raise UsageError("the shard is already closing or discarded")
        if self._open is not None:
            raise self._refuse(
                "shard.episode_open", "end the open episode before ending the shard", phase="shard_close"
            )
        self._closed = True
        done = self._close_done = threading.Event()
        self._tasks.put(("shard", done))
        return done

    def discard(self) -> None:
        """Abandon this open, unpublished shard and delete its staging directory.

        Stop producers and close encoders first. Admission closes, queued work is cancelled without being
        written, running callbacks finish, and only this handle's ``<destination>.partial`` is removed, so the
        destination can be reopened immediately. Repeating a successful discard does nothing; discarding a
        published shard raises ``UsageError`` and never touches it. A cleanup failure is delivered as a
        ``shard.discard`` finding and raised as ``WriterError``. Not callable from an ``on_complete`` callback.
        """
        self._refuse_on_writer_thread()
        with self._close_lock:
            # A caller interrupted during a terminal wait must join that request, never enqueue behind it.
            if self._close_done is not None:
                self._close_done.wait()
                self._thread.join()
                self._verifier.join()
            if self._discard_done is None:
                if not self._cancel_admission():
                    return
                self.validator.stop(cancel=True)
                if self._thread.is_alive():
                    self._discard_done = threading.Event()
                    self._tasks.put(("discard", self._discard_done))
                else:
                    self._remove_staging()
            if self._discard_done is not None:
                self._discard_done.wait()
                self._thread.join()
                self._verifier.join()
            self._await_deliveries()
            if self._discard_error is not None:
                error, self._discard_error = self._discard_error, None
                self._discard_done = None
                raise error
            # Retain a successful request even if the caller is interrupted before observing completion.
            self._discarded = True
            self._findings.stop()

    @_admitted
    def _cancel_admission(self) -> bool:
        """Close admission and drop any open frame; False when there is nothing left to discard."""
        if self.published:
            raise UsageError("a published shard cannot be discarded")
        if self._discarded:
            return False
        self._cancelled = True
        self._release_waiters()
        for episode in self.episodes:
            episode._validated.set()
        if self._open is not None:
            open_episode, self._open = self._open, None
            open_episode._closed = True
            if open_episode._frame is not None:
                open_episode._frame.discard()
        return True

    def _remove_staging(self) -> None:
        """Close the files this handle owns and delete its own staging directory, nothing else."""
        for episode in self.episodes:
            for handle in (episode.rows_file, episode.rows_handle):
                try:
                    if handle is not None:
                        handle.close()
                except Exception:  # noqa: BLE001 - closing is best effort before deletion
                    logger.exception("could not close a staging file")
        try:
            if self.sink.writer is not None:
                self.sink.writer.close()
        except Exception:  # noqa: BLE001
            logger.exception("could not close the data file")
        try:
            current = self.staging.lstat()
        except FileNotFoundError:
            return  # already gone
        try:
            token = (self.staging / ".rows" / ".owner").read_text()
        except OSError:
            token = None  # this tree partly removed by an earlier attempt, or a reservation still being set up
        if (current.st_dev, current.st_ino) != self._staging_id or token not in (None, self._owner):
            return  # a later reservation of the same path, not this handle's tree
        failure: list[BaseException] = []
        shutil.rmtree(self.staging, onexc=lambda _f, _p, exc: failure.append(exc))
        if failure or self.staging.exists():
            cause = failure[0] if failure else OSError("the directory is still present")
            message = f"{type(cause).__name__}: {cause}"
            self.emit(
                "shard.discard",
                message,
                phase="shard_close",
                effect="publication_blocked",
                path=self.staging.name,
            )
            self._discard_error = WriterError(message)

    # -- admission --------------------------------------------------------------------------------------------
    def reserve_slot(self) -> bool:
        with self._lock:
            if self.unwritten >= self.max_open_rows:
                return False
            self.unwritten += 1
            return True

    def release_slots(self, count: int = 1) -> None:
        with self._lock:
            self.unwritten -= count

    # -- worker -----------------------------------------------------------------------------------------------
    def _run(self) -> None:
        pending: tuple | None = None
        while True:
            task = pending if pending is not None else self._tasks.get()
            pending = None
            kind = task[0]
            if self._cancelled and kind in ("rows", "episode"):
                if kind == "rows":
                    self.release_slots()
                continue
            try:
                if kind == "discard":
                    stopped = threading.Event()
                    self._verify_tasks.put(("stop", stopped))
                    stopped.wait()
                    try:
                        self._remove_staging()
                    finally:
                        task[1].set()
                    return
                if kind == "rows":
                    batch = [task]
                    while True:
                        try:
                            nxt = self._tasks.get_nowait()
                        except queue.Empty:
                            break
                        if nxt[0] == "rows" and nxt[1] is task[1]:
                            batch.append(nxt)
                        else:
                            pending = nxt
                            break
                    task[1].write_rows([t[2] for t in batch])
                elif kind == "episode":
                    tables.close_rows(task[1])
                    self._verify_tasks.put(task)
                elif kind == "shard":
                    self._verify_tasks.put(task)
                    return
            except Exception as error:  # noqa: BLE001 - surfaced as a finding, never lost
                logger.exception("human1m writer task %s failed", kind)
                self.emit(
                    "writer.io_failed",
                    f"{type(error).__name__}: {error}",
                    phase="observation" if kind == "rows" else "episode_close",
                    effect="publication_blocked",
                    episode=task[1] if kind in ("rows", "episode") else None,
                    path=self._failing_path(error, task[1] if kind in ("rows", "episode") else None),
                )

    def _verify(self) -> None:
        """Second worker: verifies closed episodes and publishes, so row writing never waits on decoding.

        It alone touches the shard's data file and tables; the row thread alone touches the per-episode staging
        files, and hands an episode over once its file is closed."""
        while True:
            task = self._verify_tasks.get()
            kind = task[0]
            if kind == "stop":
                task[1].set()
                return
            if kind == "episode" and self._cancelled:
                task[1]._validated.set()
                continue
            try:
                if kind == "episode":
                    try:
                        tables.finalize_episode(task[1])
                    finally:
                        task[1]._validated.set()
                else:
                    try:
                        self.sink.finish()
                    finally:
                        task[1].set()
                    return
            except Exception as error:  # noqa: BLE001 - surfaced as a finding, never lost
                logger.exception("human1m verification task %s failed", kind)
                self.emit(
                    "writer.io_failed",
                    f"{type(error).__name__}: {error}",
                    phase="shard_close" if kind == "shard" else "episode_close",
                    effect="publication_blocked",
                    episode=task[1] if kind == "episode" else None,
                    path=self._failing_path(error, task[1] if kind == "episode" else None),
                )
                if kind == "shard":
                    task[1].set()
                    return

    def _failing_path(self, error: BaseException, episode: EpisodeWriter | None) -> str | None:
        """Shard-relative path of the file an ``OSError`` names, else of the episode's staged rows."""
        name = getattr(error, "filename", None)
        if name is None and episode is not None:
            name = self.staging / ".rows" / f"episode_{episode.index:03d}.parquet"
        try:
            return str(Path(name).relative_to(self.staging)) if name is not None else None
        except ValueError:
            return str(name)

    def submit(self, task: tuple) -> None:
        self._tasks.put(task)


class EpisodeWriter:
    """One take: its observation rows, camera MP4 reservations and subtask annotations."""

    def __init__(self, shard: ShardWriter, index: int, metadata: dict[str, Any], calibration: Mapping[str, Any]):
        self.shard = shard
        self.index = index
        self.metadata = metadata
        self.episode_id: str = metadata["episode_id"]
        self.calibration = calibration
        self.blocked = False
        self.videos: dict[str, dict[str, Any]] = {}
        self.subtasks: list[dict[str, Any]] = []
        self._frame: FrameWriter | None = None
        self._next_frame = 0
        self._last_timestamp = -math.inf
        self._closed = False
        self.rows_file: Any = None
        self.rows_handle: Any = None
        self.tracking: Any = None
        #: Set once the episode's verification and its rules have finished (or the shard was discarded).
        self._validated = threading.Event()

    def _refuse(self, code: str, message: str, *, phase: str, **where: Any) -> WriterError:
        self.shard.emit(code, message, phase=phase, episode=self, **where)
        return WriterError(message)

    def _usable(self) -> None:
        if self._closed or self.shard._cancelled:
            raise UsageError("the episode is closed or its shard was discarded")

    # -- video ------------------------------------------------------------------------------------------------
    @_admitted
    def reserve_video_path(self, video_id: str, resolution: tuple[int, int], codec: str) -> Path:
        """Return the absolute path where the caller must write this episode's MP4 for ``video_id``.

        Open the encoder there once, feed it the camera images, flush and close it, then call
        :meth:`submit_video_file`. ``video_id`` must be a declared view, ``resolution`` is ``(width, height)``
        in pixels and must match the declaration, and ``codec`` is ``"h264"`` or ``"h265"``. A refusal
        (``video.unknown``, ``video.reserved``, ``video.resolution``, ``video.codec``) raises ``WriterError``.
        """
        self._usable()
        geometry = self.shard.config.views.get(video_id) if isinstance(video_id, str) else None
        if geometry is None:
            raise self._refuse(
                "video.unknown", f"{video_id!r} is not a declared view", phase="video", video_id=video_id
            )
        if video_id in self.videos:
            raise self._refuse(
                "video.reserved", f"{video_id} was already reserved", phase="video", video_id=video_id
            )
        if not (
            isinstance(resolution, (tuple, list))
            and len(resolution) == 2
            and all(checks.is_int(v) for v in resolution)
            and tuple(resolution) == (geometry.width, geometry.height)
        ):
            raise self._refuse(
                "video.resolution",
                f"{video_id} resolution differs from its declaration",
                phase="video",
                video_id=video_id,
                observed=resolution if isinstance(resolution, (tuple, list)) else None,
                expected=[geometry.width, geometry.height],
                unit="pixels",
            )
        if codec not in schema.CODECS:
            raise self._refuse(
                "video.codec", f"codec must be one of {schema.CODECS}", phase="video", video_id=video_id
            )
        path = self.shard.staging / schema.VIDEO_PATH.format(
            video_key=video_id, chunk_index=0, file_index=self.index
        )
        if not path.resolve().is_relative_to(self.shard.staging.resolve()):
            raise self._refuse("video.path", f"{video_id} resolves outside the staging directory", phase="video")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.videos[video_id] = {
            "path": path, "codec": codec, "frames": None, "failed": False,
            "timing": None, "capture": None, "capture_done": threading.Event(),
        }  # fmt: skip
        self.shard.validator.video_reserved(self, video_id, path)
        return path.resolve()

    @_admitted
    def submit_video_file(
        self,
        video_id: str,
        frame_count: int | None = None,
        *,
        failure_reason: str | None = None,
        timing: VideoTiming | None = None,
    ) -> None:
        """Report a closed MP4, or report that recording this view failed.

        Supply exactly one of ``frame_count`` (images written to the closed file; verified against the decoded
        count when the episode closes) or a nonblank ``failure_reason``. A failure releases the reservation,
        delivers ``video.capture_failed`` with the reason as its message, and blocks publication. Anything else
        is refused with ``WriterError``. ``timing`` (a :class:`~data_quality_toolkit.human1m.types.VideoTiming`)
        says what the MP4's presentation times mean; it is validated at every level and evaluated at ``capture``
        and above, and omitting it leaves capture-timing assessments unknown.
        """
        self._usable()
        entry = self.videos.get(video_id)
        if entry is None:
            raise self._refuse(
                "video.unreserved", f"{video_id} has no reserved path", phase="video", video_id=video_id
            )
        if entry["frames"] is not None or entry["failed"]:
            raise self._refuse(
                "video.submitted", f"{video_id} was already submitted", phase="video", video_id=video_id
            )
        if failure_reason is not None:
            if frame_count is not None:
                raise self._refuse(
                    "video.failure_reason",
                    "supply a frame count or a failure_reason, not both",
                    phase="video",
                    video_id=video_id,
                )
            if not isinstance(failure_reason, str) or not failure_reason.strip():
                raise self._refuse(
                    "video.failure_reason",
                    "failure_reason must be a nonempty string",
                    phase="video",
                    video_id=video_id,
                )
            if timing is not None:
                raise self._refuse(
                    "timing.invalid", "timing applies to a successful submission", phase="video", video_id=video_id
                )
            entry["failed"] = True
            self.shard.validator.video_closed(self, video_id, analyse=False)
            self.shard.emit(
                "video.capture_failed",
                failure_reason,
                phase="video",
                effect="publication_blocked",
                episode=self,
                video_id=video_id,
            )
            return
        if not checks.is_int(frame_count) or frame_count < 0:
            raise self._refuse(
                "video.frame_count",
                "frame_count must be a nonnegative integer",
                phase="video",
                video_id=video_id,
                observed=frame_count if isinstance(frame_count, (int, float, str)) else None,
            )
        if not entry["path"].is_file():
            raise self._refuse(
                "video.missing",
                f"{video_id} has no closed file at its reserved path",
                phase="video",
                video_id=video_id,
                path=str(entry["path"].relative_to(self.shard.staging)),
            )
        if timing is not None:
            problem = check_timing(timing, frame_count)
            if problem:
                raise self._refuse("timing.invalid", problem, phase="video", video_id=video_id)
            entry["timing"] = timing
        entry["frames"] = frame_count
        self.shard.validator.video_closed(self, video_id, analyse=timing is not None)

    # -- subtasks ---------------------------------------------------------------------------------------------
    @_admitted
    def write_subtask(
        self, label: str, *, start: float, end: float, source_id: str, attributes: Mapping[str, Any] | None = None
    ) -> None:
        """Record one completed annotation occurrence on the episode clock.

        ``start`` and ``end`` are finite seconds with ``0 <= start < end``; the interval includes ``start`` and
        excludes ``end``. ``attributes`` may only name columns declared in ``config.subtask_columns``. With no
        subtasks the episode is tier ``T1``; with any it is ``T1_T2`` and the occurrences must cover every
        observation without gaps or overlaps, which is checked when the episode closes.
        """
        self._usable()
        problem = None
        if not isinstance(label, str) or not label or not isinstance(source_id, str) or not source_id:
            problem = "label and source_id must be nonempty strings"
        elif not (checks.is_real(start) and checks.is_real(end)):
            problem = "start and end must be numbers"
        elif not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
            problem = "start must be finite and nonnegative, and end must exceed it"
        elif not isinstance(attributes or {}, Mapping) or set(attributes or {}) - set(
            self.shard.config.subtask_columns
        ):
            problem = "attributes must name columns declared in config.subtask_columns"
        else:
            problem = tables.check_subtask_values(attributes or {}, self.shard.config.subtask_columns)
        if problem:
            raise self._refuse(
                "subtask.invalid",
                problem,
                phase="episode_close",
                source_id=source_id if isinstance(source_id, str) else None,
            )
        self.subtasks.append(
            {
                "label": label,
                "start": float(start),
                "end": float(end),
                "source_id": source_id,
                "attributes": copy.deepcopy(dict(attributes or {})),
            }
        )

    # -- frames -----------------------------------------------------------------------------------------------
    @_admitted
    def begin_frame(
        self, frame_index: int, timestamp: float, *, source_timing: Mapping[str, Any] | None = None
    ) -> FrameWriter:
        """Reserve the next observation row and return its handle.

        ``frame_index`` must be the next consecutive integer (starting at 0) and ``timestamp`` a finite,
        nonnegative, strictly increasing number of seconds on the episode's data clock. Raises
        ``BlockingIOError`` when the bounded buffer is full; nothing is consumed, so retry the same call. Only
        one frame is open at a time. ``source_timing`` maps each independently timed source to
        ``Measured(at)``, ``Interpolated(before, after)`` or ``None`` (observed unavailable); an omitted source
        is unknown. It is validated at every level and evaluated at ``capture`` and above.
        """
        self._usable()
        located = {"frame_index": frame_index if checks.is_int(frame_index) else None}
        if self._frame is not None:
            raise self._refuse(
                "frame.open", "end the open frame before beginning another", phase="observation", **located
            )
        if not checks.is_int(frame_index) or frame_index != self._next_frame:
            raise self._refuse(
                "frame.index",
                f"expected frame_index {self._next_frame}",
                phase="observation",
                observed=frame_index if checks.is_int(frame_index) else None,
                expected=self._next_frame,
                **located,
            )
        if not checks.is_real(timestamp) or not math.isfinite(timestamp) or timestamp < 0:
            raise self._refuse(
                "frame.timestamp",
                "timestamp must be finite and nonnegative",
                phase="observation",
                unit="s",
                **located,
            )
        if timestamp <= self._last_timestamp:
            raise self._refuse(
                "frame.timestamp",
                "timestamps must increase",
                phase="observation",
                observed=float(timestamp),
                expected=self._last_timestamp,
                unit="s",
                **located,
            )
        with np.errstate(over="ignore"):
            stored, previous = np.float32(timestamp), np.float32(max(self._last_timestamp, 0.0))
        if not np.isfinite(stored) or (self._next_frame > 0 and stored <= previous):
            raise self._refuse(
                "frame.timestamp",
                "timestamp is not finite and distinct from the previous one at float32 precision",
                phase="observation",
                observed=float(timestamp),
                expected=self._last_timestamp,
                unit="s",
                **located,
            )
        problem = check_source_timing(source_timing, float(timestamp)) if source_timing is not None else None
        if problem:
            raise self._refuse("timing.invalid", problem, phase="observation", **located)
        if not self.shard.reserve_slot():
            raise BlockingIOError("the observation buffer is full")
        self._frame = FrameWriter(self, frame_index, float(timestamp), dict(source_timing or {}))
        return self._frame

    def frame_done(self, frame: FrameWriter, kept: bool) -> None:
        self._frame = None
        if kept:
            self._next_frame += 1
            self._last_timestamp = frame.timestamp

    # -- closing ----------------------------------------------------------------------------------------------
    def end_episode(self, *, wait_for_validation: bool = False) -> bool:
        """Close episode input and queue its verification; returns immediately unless ``wait_for_validation``.

        An open frame is discarded and reported as ``frame.abandoned``, which blocks publication. With
        ``wait_for_validation=True`` the call also waits until every row is stored, the video and stored-data
        checks of this episode have run and every finding raised so far has been delivered; otherwise episode
        findings may arrive after this returns. Do not wait from a handler or ``on_complete``.

        Returns ``False`` only when it waited and a check of this episode failed (a finding with effect
        ``publication_blocked``) or the shard was discarded; otherwise ``True``.
        """
        if wait_for_validation:
            self.shard._refuse_on_writer_thread()
        self._end_episode()
        if not wait_for_validation:
            return True
        return self.shard._wait_for(self._validated) and not self.blocked

    @_admitted
    def _end_episode(self) -> None:
        self._usable()
        if self._frame is not None:
            index = self._frame.frame_index
            self._frame.discard()
            self.shard.emit(
                "frame.abandoned",
                f"frame {index} was begun and never ended",
                phase="episode_close",
                effect="publication_blocked",
                episode=self,
                frame_index=index,
            )
        self._closed = True
        self.shard._open = None
        self.shard.submit(("episode", self))

    # -- worker side ------------------------------------------------------------------------------------------
    def write_rows(self, rows: list[dict[str, Any]]) -> None:
        ok = True
        try:
            tables.append_rows(self, rows)
        except Exception as error:  # noqa: BLE001
            ok = False
            self.shard.emit(
                "writer.io_failed",
                f"{type(error).__name__}: {error}",
                phase="observation",
                effect="publication_blocked",
                episode=self,
                frame_index=rows[0]["frame_index"],
                path=self.shard._failing_path(error, self),
            )
        self.shard.release_slots(len(rows))
        for row in rows:
            callback = row["on_complete"]
            if ok and callback is not None:
                try:
                    callback()
                except BaseException:  # noqa: BLE001 - an application callback cannot own the worker lifetime
                    logger.exception("on_complete raised for frame %d", row["frame_index"])
        handed = False
        if ok:
            try:
                handed = self.shard.validator.rows_written(self, rows)
            except Exception:  # noqa: BLE001 - a rule must never break recording
                logger.exception("tracking rules failed")
        if not handed:
            for row in rows:
                if not ok:
                    self.shard._frame_failed(self.index, row["frame_index"])
                self.shard._frame_validated(self.index, row["frame_index"])


class FrameWriter:
    """One observation row under construction: write every field, then ``end``."""

    def __init__(
        self, episode: EpisodeWriter, frame_index: int, timestamp: float, source_timing: dict | None = None
    ) -> None:
        self.episode = episode
        self.source_timing = source_timing or {}
        self.frame_index = frame_index
        self.timestamp = timestamp
        self.fields: dict[str, np.ndarray] = {}
        self._finished = False

    def _refuse(self, code: str, message: str, **where: Any) -> WriterError:
        return self.episode._refuse(code, message, phase="observation", frame_index=self.frame_index, **where)

    @_admitted
    def write(self, field: str, value: Any) -> None:
        """Copy one numeric field into the open row.

        ``field`` is one of the ten schema names (camera position and rotation; per hand: joint positions,
        joint rotations, visibility mask, confidence) or a declared per-frame ``camera_extrinsics/T_<i>_<j>``
        feature. The value is copied, so the caller may reuse its buffer at once. A refused value raises
        ``WriterError`` and is not admitted, so the caller can write a corrected one.
        """
        if self._finished or self.episode.shard._cancelled:
            raise UsageError("the frame is finished or its shard was discarded")
        checked = checks.check_value(field, value, self.episode.shard.declared)
        if isinstance(checked, str):
            raise self._refuse(
                "observation.invalid",
                checked,
                field=field if isinstance(field, str) else None,
                **checks.shape_evidence(field, value, self.episode.shard.declared),
            )
        if field in self.fields:
            raise self._refuse("observation.duplicate", f"{field} was already written", field=field)
        self.fields[field] = checked

    def end(self, on_complete: Callable[[], None] | None = None, *, wait_for_validation: bool = False) -> bool:
        """Check the row is complete and enqueue it; returns immediately unless ``wait_for_validation``.

        With ``wait_for_validation=True`` the call also waits until this row is stored, every rule that reads
        it has run and every finding raised so far has been delivered to the handler. Do not wait from a
        handler or ``on_complete``. A refused row raises before any wait. Returns ``False`` only when it waited
        and a check of this row failed (a finding with effect ``publication_blocked``, such as a failed write)
        or the shard was discarded; otherwise ``True``.

        ``on_complete()`` runs once on the writer thread after the row group holding this frame is flushed to
        the episode's staging file (handed to the operating system, not synced). It is not called when the
        write fails; that is reported as a finding. A missing, duplicate or inconsistent field raises
        ``WriterError`` and leaves the frame open.
        """
        shard = self.episode.shard
        if wait_for_validation:
            shard._refuse_on_writer_thread()
        waiter = self._end(on_complete, wait_for_validation)
        if waiter is None:
            return True
        return shard._wait_for(waiter.event) and not waiter.failed

    @_admitted
    def _end(self, on_complete: Callable[[], None] | None, track: bool) -> _Waiter | None:
        if self._finished or self.episode.shard._cancelled:
            raise UsageError("the frame is finished or its shard was discarded")
        needed = {c.name for c in schema.SUPPLIED_COLUMNS} | {
            n for n, d in self.episode.shard.declared.items() if d.get("per_frame")
        }
        missing = sorted(needed - set(self.fields))
        if missing:
            raise self._refuse(
                "observation.missing",
                f"frame {self.frame_index} lacks {', '.join(missing)}",
                field=missing[0],
                observed="absent",
                expected="required",
            )
        far = False
        for side in schema.SIDES:
            error, side_far = checks.check_hand(side, self.fields)
            if error:
                raise self._refuse("observation.invalid", error)
            far = far or side_far
        if far:
            self.episode.shard.emit(
                "hand.joint_far",
                f"a hand joint is farther than {schema.MAX_JOINT_RANGE_M:g} m from the camera",
                phase="observation",
                severity="warning",
                episode=self.episode,
                frame_index=self.frame_index,
                expected=schema.MAX_JOINT_RANGE_M,
                unit="m",
            )
        self._finished = True
        self.episode.frame_done(self, kept=True)
        waiter = None
        if track:
            waiter = _Waiter()
            with self.episode.shard._lock:
                self.episode.shard._waiters[(self.episode.index, self.frame_index)] = waiter
        self.episode.shard.submit(
            (
                "rows",
                self.episode,
                {
                    "frame_index": self.frame_index,
                    "timestamp": self.timestamp,
                    "fields": self.fields,
                    "source_timing": self.source_timing,
                    "on_complete": on_complete,
                },
            )
        )
        return waiter

    @_admitted
    def discard(self) -> None:
        """Abandon the frame and release its slot, so the same ``frame_index`` can begin again."""
        if not self._finished:
            self._finished = True
            self.episode.frame_done(self, kept=False)
            self.episode.shard.release_slots()

    def __enter__(self) -> FrameWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._finished:
            return
        if exc_type is None:
            self.end()
        else:
            self.discard()
