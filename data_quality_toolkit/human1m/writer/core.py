# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shard, episode and frame handles of the Human-1M writer.

Every call returns immediately except ``discard``, ``end_shard`` (which waits unless given ``on_complete`` or
``wait_for_validation=False``) and the end calls asked to wait with ``wait_for_validation=True``. Worker
threads write rows, verify closed videos and publish, and one more delivers findings to ``on_validation``, so a
slow handler never delays a producer. Every validation outcome is reported through those findings and never
raised. A call that refuses its input consumes nothing and returns ``False``, or ``None`` where it would return
a handle or path. ``UsageError`` marks misuse of a handle and ``BlockingIOError`` from ``begin_frame`` is a
capacity signal; neither is validation.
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
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import schema
from ..types import ShardConfig, ValidationFinding, VideoTiming
from . import checks, tables
from .checks import Issue, Refused, UsageError
from .delivery import Dispatcher
from .validator import RULES, CapturePolicy, Validator, check_timing, level_rank
from .validator.rules import DEFAULT_LEVEL, POLICIES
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


def _refusable(default):
    """A refused call (its ``input_rejected`` finding already raised) returns ``default`` instead of raising."""

    def decorate(method):
        @functools.wraps(method)
        def wrapper(*args, **kwargs):
            try:
                return method(*args, **kwargs)
            except Refused:
                return default

        return wrapper

    return decorate


#: Bound on frames that were begun but are not yet in a file. Internal: not part of the public API.
MAX_OPEN_ROWS = 256
_VIEW_ID = re.compile(re.escape(schema.IMAGE_PREFIX) + r"[A-Za-z0-9_]+")


def begin_shard(
    destination: str | Path,
    config: ShardConfig | Mapping[str, Any],
    *,
    validation_level: str = DEFAULT_LEVEL,
    validation_policy: str = "strict",
    on_validation: Callable[[ValidationFinding], None] | None = None,
) -> ShardWriter | None:
    """Reserve a new shard at ``destination`` and return its handle, or ``None`` if it was refused.

    Parameters
    ----------
    destination : str or path
        Final shard directory. It must not exist and its parent must be a writable directory. Staging lives in
        ``<destination>.partial`` until the shard is published by an atomic rename.
    config : ShardConfig or mapping
        Layout (``collection`` or ``packaging``), nominal ``fps``, the delivered ``views`` (camera names; each
        camera's size and codec come from its first usable file) and optional ``vendor_id``,
        ``subtask_columns`` and ``calibration_features``. A mapping uses the same keys.
    validation_level : {"integrity", "capture", "audit"}, optional
        Fixed for the shard's life and cumulative. ``integrity`` (default) keeps the input, media and
        publication checks; ``capture`` adds recording-health rules; ``audit`` adds readback of the stored
        tables. See the Human-1M validation page of the documentation.
    validation_policy : {"strict", "warn"}, optional
        ``strict`` (default) refuses or blocks on every error finding. ``warn`` runs the same checks but reports
        publication blocks and semantic value and timing problems as warnings and keeps the value. A value that
        cannot be stored (unknown field, wrong type or shape), misuse, failures to encode, store, read back or
        publish, other refusals, and the blocks that keep the shard readable (video and frame media checks, shard
        close and audit blocks, a view never submitted) behave as under ``strict``.
    on_validation : callable, optional
        Called with one immutable :class:`~data_quality_toolkit.human1m.types.ValidationFinding` per finding,
        on a delivery thread of the writer, in raise order, until :meth:`ShardWriter.end_shard` or
        :meth:`ShardWriter.discard` returns. Keep it brief; do not call ``end_shard`` or ``discard`` from it.
        An exception it raises is logged and otherwise ignored.

    Returns
    -------
    ShardWriter or None
        ``None`` when the destination's free space is below the ``capture`` floor: the ``storage.free_space``
        finding is delivered to ``on_validation`` and nothing was created.

    Raises
    ------
    UsageError
        The configuration, ``validation_level``, ``validation_policy`` or ``on_validation`` is invalid, or the
        destination or its ``.partial`` staging directory already exists, or the parent is not a directory; nothing
        was created.
    OSError
        The staging directory could not be created.
    """
    try:
        level_rank(validation_level)
    except ValueError as error:
        raise UsageError(str(error)) from None
    if validation_policy not in POLICIES:
        raise UsageError(f"validation_policy must be one of {POLICIES}, got {validation_policy!r}")
    if on_validation is not None and not callable(on_validation):
        raise UsageError("on_validation must be callable")
    try:
        return ShardWriter(Path(destination), config, on_validation, validation_level, validation_policy)
    except Refused:
        return None


def _config(raw: ShardConfig | Mapping[str, Any]) -> ShardConfig:
    """The documented mapping form, or an existing ``ShardConfig``; raises ``ValueError`` naming what is wrong."""
    if isinstance(raw, ShardConfig):
        return _snapshot(raw)
    if not isinstance(raw, Mapping):
        raise ValueError("config must be a mapping")
    views = raw.get("views")
    if isinstance(views, (str, bytes, Mapping)) or not isinstance(views, Sequence):
        raise ValueError("config.views must be a sequence of video IDs")
    return _snapshot(
        ShardConfig(
            layout=raw.get("layout"),  # type: ignore[arg-type]
            fps=raw.get("fps"),  # type: ignore[arg-type]
            views=tuple(views),
            vendor_id=raw.get("vendor_id"),
            subtask_columns=raw.get("subtask_columns", {}),
            calibration_features=raw.get("calibration_features", {}),
            capture_policy=raw.get("capture_policy"),
            recorded_with_mock_data=raw.get("recorded_with_mock_data", False),
        )
    )


def _snapshot(config: ShardConfig) -> ShardConfig:
    """A copy that later changes to the caller's mappings cannot reach."""
    try:
        return dataclasses.replace(
            config,
            views=tuple(config.views) if isinstance(config.views, Sequence) else config.views,
            subtask_columns=copy.deepcopy(config.subtask_columns),
            calibration_features=copy.deepcopy(config.calibration_features),
        )
    except Exception as error:  # noqa: BLE001 - an uncopyable declaration is a malformed one
        raise ValueError(f"config cannot be copied: {error}") from error


class ShardWriter:
    """Owns episode ordering, the shared tables and publication of one shard directory.

    ``published`` is ``True`` once the shard directory was published as verified, so a completion callback can
    read the outcome from it."""

    def __init__(
        self,
        destination: Path,
        config: ShardConfig | Mapping[str, Any],
        on_validation: Callable[[ValidationFinding], None] | None,
        validation_level: str = DEFAULT_LEVEL,
        validation_policy: str = "strict",
    ) -> None:
        self._findings = Dispatcher(on_validation)
        self.level = validation_level
        self.warn = validation_policy == "warn"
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
        self._discard_failed = False
        self._close_lock = threading.RLock()
        self._admit = threading.RLock()
        try:
            self._open_shard(config, destination)
        except BaseException:
            self._findings.stop(wait=False)  # a refusal returns without waiting for the handler
            raise

    def _open_shard(self, config, destination: Path) -> None:
        try:
            self.config = _config(config)
        except ValueError as error:
            raise UsageError(str(error)) from None
        self._check_config(self.config)
        self.validator = Validator(self, self.level, CapturePolicy.from_mapping(self.config.capture_policy))
        # Advisory: publication itself refuses a destination that appears later.
        if destination.exists():
            raise UsageError(f"{destination} already exists")
        self.staging = destination.with_name(destination.name + ".partial")
        if self.staging.exists():
            raise UsageError(f"{self.staging} already exists")
        if not destination.parent.is_dir():
            raise UsageError(f"{destination.parent} is not a directory")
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
        self.staging.mkdir()
        reserved = self.staging.lstat()
        self._staging_id = (reserved.st_dev, reserved.st_ino)
        # Names this handle's tree, so a retried discard never deletes a later reservation of the same path.
        # It sits in .rows, which publication removes.
        self._owner = uuid.uuid4().hex
        (self.staging / ".rows").mkdir()
        (self.staging / ".rows" / ".owner").write_text(self._owner)
        self.extra, self.declared = tables.calibration_columns(self.config.calibration_features)
        self.data_sources: dict[str, Any] | None = None
        self.unwritten = 0
        #: ``(width, height, codec)`` of each camera, set by its first usable verified file in episode order.
        self.geometry: dict[str, tuple[int, int, str]] = {}
        self.episodes: list[EpisodeWriter] = []
        self._episode_ids: set[str] = set()
        self.staging_schema: Any = None  # built once, on first staged write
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
        hard: bool = False,
        **where: Any,
    ) -> None:
        """Deliver one finding. A raising handler never affects files or the shard's outcome.

        ``hard`` marks a write failure (nothing valid to publish), which the ``warn`` policy never downgrades.

        An ``error`` defaults to ``input_rejected``; a ``warning`` or ``info`` to ``continues``;
        ``publication_blocked`` also marks the shard (and the episode) as not publishable."""
        rule = RULES.get(code)
        if rule is not None and rule.rank > self._rank:
            return
        if effect is None:
            effect = "continues" if severity in ("info", "warning") else "input_rejected"
        if effect == "publication_blocked" and self.warn and not hard:
            severity, effect = "warning", "continues"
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

    def _refuse(self, code: str, message: str, *, phase: str, **where: Any) -> Refused:
        self.emit(code, message, phase=phase, **where)
        return Refused(message)

    def _check_config(self, c: ShardConfig) -> None:
        """Raise ``UsageError`` for a declaration the writer cannot be opened with."""
        if c.layout not in schema.LAYOUTS:
            raise UsageError(f"layout must be one of {schema.LAYOUTS}")
        if not checks.is_int(c.fps) or c.fps <= 0:
            raise UsageError("fps must be a positive integer")
        if not c.views:
            raise UsageError("at least one view must be declared")
        if isinstance(c.views, (str, bytes, Mapping)) or not isinstance(c.views, Sequence):
            raise UsageError("views must be a sequence of video IDs")
        for key in c.views:
            if not isinstance(key, str) or not _VIEW_ID.fullmatch(key):
                raise UsageError(
                    f"view {key!r} must be 'observation.images.' plus letters, digits and underscores"
                )
        if len(set(c.views)) != len(c.views):
            raise UsageError("each view must be declared once")
        for problem in (
            tables.check_calibration_features(c.calibration_features, c.views),
            tables.check_subtask_columns(c.subtask_columns),
        ):
            if problem:
                raise UsageError(problem)
        if not isinstance(c.recorded_with_mock_data, bool):
            raise UsageError("recorded_with_mock_data must be a boolean")
        if c.layout == "packaging" and not c.vendor_id:
            raise UsageError("the packaging layout needs a vendor_id")
        if c.layout == "collection" and c.vendor_id:
            raise UsageError("vendor_id belongs to the packaging layout only")
        try:
            CapturePolicy.from_mapping(c.capture_policy)
        except ValueError as error:
            raise UsageError(f"capture_policy: {error}") from None

    # -- handles ----------------------------------------------------------------------------------------------
    @_refusable(None)
    @_admitted
    def begin_episode(
        self,
        metadata: Mapping[str, Any],
        calibration: Mapping[str, Any],
        *,
        unavailable_fields: Iterable[str] = (),
    ) -> EpisodeWriter | None:
        """Open the next episode and return its handle, or ``None`` if the values were refused.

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
        unavailable_fields : iterable of str, keyword-only
            Fields this episode has no source for: any of the ten observation fields (camera position
            and rotation; per hand the joint positions, joint rotations, visibility mask and confidence).
            They are omitted from every frame and stored as nulls, and the episode's availability is persisted.
            Declaring is the only way to omit a field: an undeclared omission is refused and a declared field
            cannot be written. Empty by default.

        Returns
        -------
        EpisodeWriter or None
            ``None`` when the values were refused (finding ``episode.metadata``,
            ``episode.duplicate`` or ``calibration.inconsistent``);
            nothing was opened.

        Raises
        ------
        UsageError
            The shard is closed or discarded, another episode is still open, or ``unavailable_fields`` names a
            field that is unknown or cannot be omitted.
        """
        if self._closed or self._cancelled:
            raise UsageError("the shard is closed")
        unavailable = checks.normalize_unavailable(unavailable_fields)
        if self._open is not None:
            raise UsageError("end the open episode before beginning another")
        if not isinstance(metadata, Mapping):
            raise self._refuse("episode.metadata", "metadata must be a mapping", phase="declaration")
        issues, errors = checks.check_metadata(metadata, self.config.layout == "collection")
        try:
            calibration = copy.deepcopy(calibration)
        except Exception:  # noqa: BLE001 - an uncopyable value is a malformed calibration
            calibration = None
        validated: dict[str, Any] = {}
        cal_issues, cal_errors, cal_where = tables.check_calibration(calibration, self.config, validated)
        eid = metadata.get("episode_id") if isinstance(metadata.get("episode_id"), str) else None
        if errors or cal_errors:
            raise self._refuse(
                "episode.metadata",
                "; ".join(errors + cal_errors),
                phase="declaration",
                episode_id=eid,
                **({} if errors else cal_where),
            )
        if metadata["episode_id"] in self._episode_ids:
            raise self._refuse(
                "episode.duplicate",
                f"episode {metadata['episode_id']} already exists in this shard",
                phase="declaration",
                episode_id=eid,
            )
        inconsistent, incon_where = tables.check_calibration_consistency(validated)
        if inconsistent:
            raise self._refuse(
                "calibration.inconsistent",
                "; ".join(inconsistent),
                phase="declaration",
                episode_id=eid,
                **incon_where,
            )
        episode = EpisodeWriter(self, len(self.episodes), dict(metadata), calibration, unavailable)
        self.validator.episode_started(episode)
        if unavailable and self.warn:
            self.emit(
                "episode.unavailable_fields",
                "declared unavailable and stored as null: " + ", ".join(sorted(unavailable)),
                phase="declaration",
                severity="warning",
                episode=episode,
                observed=sorted(unavailable),
            )
        for subject, source, code, check, missing in checks.skipped_checks(unavailable):
            if not self.validator.enabled(code):
                continue
            self.emit(
                "validation.skipped",
                f"{check} was not evaluated for {subject}: {missing} is unavailable for this episode",
                phase="declaration",
                severity="info",
                episode=episode,
                field=missing,
                source_id=source,
                observed="unavailable",
                expected=code,
            )
        for issue in (*issues, *cal_issues):
            self.emit_issue(issue, episode)
        self.episodes.append(episode)
        self._episode_ids.add(episode.episode_id)
        self._open = episode
        return episode

    def end_shard(
        self,
        on_complete: Callable[[], None] | None = None,
        *,
        wait_for_validation: bool | None = None,
        data_sources: Mapping[str, Any] | None = None,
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
        handling has finished; every finding, including a failure, is delivered before it, and none
        follows it, except ``shard.discard`` if a later ``discard()`` fails.
        Completion reports a terminal outcome, including failure; an exception from the callback is logged.
        Do not call ``end_shard`` or ``discard`` from a handler or ``on_complete``.

        ``data_sources`` (``{"hands": {...}, "cameras": {view_id: {...}}}``, see ``human1m.data_sources``) declares
        how the stored hand poses and videos of every episode in the shard were produced. It is validated
        and copied before anything closes and stored in ``meta/info.json``; an invalid value raises ``UsageError``.

        Returns ``False`` only when it waited and the shard was not published as verified (a finding with
        effect ``publication_blocked``); otherwise ``True``. Without waiting, ``True`` does not mean publication
        succeeded. Raises
        ``UsageError`` if the shard is already closing or discarded, or an episode is still open; nothing was
        closed in the second case, so end the episode and call again.
        """
        self._refuse_on_writer_thread()
        if on_complete is not None and not callable(on_complete):
            raise UsageError("on_complete must be callable")
        if wait_for_validation is not None and not isinstance(wait_for_validation, bool):
            raise UsageError("wait_for_validation must be a bool")
        wait = on_complete is None if wait_for_validation is None else bool(wait_for_validation)
        declared = checks.take_data_sources(data_sources, self.config.views)
        with self._close_lock:
            done = self._close_admission(declared)
            self.validator.close_admission()
            if on_complete is None and wait:
                self._finish(done)
                return self.published and not self.failed and not self._findings.lost
        if on_complete is None:
            on_complete = _no_callback
        self._completer = threading.Thread(
            target=self._complete, args=(done, on_complete), name="human1m-complete", daemon=True
        )
        self._completer.start()
        if wait:
            self._completer.join()
            return self.published and not self.failed and not self._findings.lost
        return True

    def _finish(self, done: threading.Event) -> None:
        """Wait for the close request to settle, then stop every helper and deliver every finding."""
        done.wait()
        self._thread.join()
        self._verifier.join()
        self.validator.stop()
        self._await_deliveries()
        if self.published:
            self._findings.stop()
        else:  # a failed shard keeps no idle thread; a finding raised later by discard() starts a new one
            self._findings.idle_stop()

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

    def _release_waiters(self, *, failed: bool = False) -> None:
        with self._lock:
            waiters, self._waiters = list(self._waiters.values()), {}
        for waiter in waiters:
            waiter.failed = waiter.failed or failed
            waiter.event.set()

    def _wait_for(self, event: threading.Event) -> bool:
        """Block until ``event`` is set, then until every finding raised so far was delivered.

        False when the shard was discarded first, so nothing was validated."""
        self._refuse_on_writer_thread()
        while not event.wait(0.1):
            if self._cancelled:
                return False
        self._await_deliveries()
        return not self._cancelled and not self._findings.lost

    def _refuse_on_writer_thread(self) -> None:
        own = (self._thread, self._verifier, self._findings.thread, getattr(self, "_completer", None))
        if threading.current_thread() in own:
            raise UsageError("shutdown cannot be requested from a handler or on_complete; signal another thread")

    @_admitted
    def _close_admission(self, declared: dict[str, Any] | None = None) -> threading.Event:
        """Stop admission and queue the shard close; the caller waits for the returned event.

        ``declared`` is the shard's ``data_sources`` snapshot, kept only by the call that closes."""
        if self._closed or self._cancelled:
            raise UsageError("the shard is already closing or discarded")
        if self._open is not None:
            raise UsageError("end the open episode before ending the shard")
        self._closed = True
        self.data_sources = declared
        done = self._close_done = threading.Event()
        self._tasks.put(("shard", done))
        return done

    def discard(self) -> bool:
        """Abandon this open, unpublished shard and delete its staging directory.

        Stop producers and close encoders first. Admission closes, queued work is cancelled without being
        written, running callbacks finish, and only this handle's ``<destination>.partial`` is removed, so the
        destination can be reopened immediately. Repeating a successful discard does nothing; discarding a
        published shard raises ``UsageError`` and never touches it. A cleanup failure is delivered as a
        ``shard.discard`` finding and returns ``False``; otherwise returns ``True``. Not callable from an
        ``on_complete`` callback.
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
                    return True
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
            if self._discard_failed:
                self._discard_failed = False
                self._discard_done = None
                return False
            # Retain a successful request even if the caller is interrupted before observing completion.
            self._discarded = True
            self._findings.stop()
            return True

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
        """Close the files this handle owns and delete its own staging directory, nothing else. Never raises:
        any cleanup failure is delivered as a ``shard.discard`` finding before the caller is released."""
        try:
            self._remove_staging_tree()
        except Exception as error:  # noqa: BLE001 - discard must end even when cleanup fails unexpectedly
            self._discard_cleanup_failed(error)

    def _discard_cleanup_failed(self, cause: BaseException) -> None:
        self.emit(
            "shard.discard",
            f"{type(cause).__name__}: {cause}",
            phase="shard_close",
            effect="publication_blocked",
            hard=True,
            path=self.staging.name,
        )
        self._discard_failed = True

    def _remove_staging_tree(self) -> None:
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
            self._discard_cleanup_failed(failure[0] if failure else OSError("the directory is still present"))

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
                try:
                    self._task_failed(error, kind, task, "observation" if kind == "rows" else "episode_close")
                finally:
                    if kind == "episode":
                        task[1]._validated.set()  # never handed to the verifier, so nothing else will signal it

    def _task_failed(self, error: Exception, kind: str, task: tuple, phase: str) -> None:
        """Post the failure as a blocking finding. Callers signal any waiter only after this returns."""
        logger.exception("human1m writer task %s failed", kind)
        episode = task[1] if kind in ("rows", "episode") else None
        self.emit(
            "writer.io_failed",
            f"{type(error).__name__}: {error}",
            phase=phase,
            effect="publication_blocked",
            hard=True,
            episode=episode,
            path=self._failing_path(error, episode),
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
            done = task[1]._validated if kind == "episode" else task[1]
            try:
                if kind == "episode":
                    tables.finalize_episode(task[1])
                else:
                    self.sink.finish()
            except Exception as error:  # noqa: BLE001 - surfaced as a finding, never lost
                self._task_failed(error, kind, task, "shard_close" if kind == "shard" else "episode_close")
            finally:
                done.set()  # after any failure finding was posted, so a waiter cannot return before it
            if kind == "shard":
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

    def __init__(
        self,
        shard: ShardWriter,
        index: int,
        metadata: dict[str, Any],
        calibration: Mapping[str, Any],
        unavailable: frozenset[str] = frozenset(),
    ):
        self.shard = shard
        self.unavailable = unavailable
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

    def _refuse(self, code: str, message: str, *, phase: str, **where: Any) -> Refused:
        self.shard.emit(code, message, phase=phase, episode=self, **where)
        return Refused(message)

    def _flag(self, code: str, message: str, *, phase: str, **where: Any) -> None:
        """Refuse on a failed check; under the ``warn`` policy report it as a warning and carry on."""
        if not self.shard.warn:
            raise self._refuse(code, message, phase=phase, **where)
        self.shard.emit(code, message, phase=phase, severity="warning", episode=self, **where)

    def _usable(self) -> None:
        if self._closed or self.shard._cancelled:
            raise UsageError("the episode is closed or its shard was discarded")

    # -- video ------------------------------------------------------------------------------------------------
    @_admitted
    def reserve_video_path(self, video_id: str) -> Path:
        """Return the absolute path where the caller must write this episode's MP4 for ``video_id``.

        Open the encoder there once, feed it the camera images, flush and close it, then call
        :meth:`submit_video_file`. ``video_id`` must be a declared view. Encode H.264 or H.265 at any size: the
        first usable file of a camera sets its size and codec for the shard, and later files must match. An
        undeclared ``video_id`` or reserving one twice raises ``UsageError``; the file itself is checked when
        the episode closes. Filesystem failures raise ``OSError``.
        """
        self._usable()
        if not isinstance(video_id, str) or video_id not in self.shard.config.views:
            raise UsageError(f"{video_id!r} is not a declared view")
        if video_id in self.videos:
            raise UsageError(f"{video_id} was already reserved")
        path = self.shard.staging / schema.VIDEO_PATH.format(
            video_key=video_id, chunk_index=0, file_index=self.index
        )
        if not path.resolve().is_relative_to(self.shard.staging.resolve()):
            raise UsageError(f"{video_id} resolves outside the staging directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.videos[video_id] = {
            "path": path, "frames": None, "failed": False,
            "timing": None, "capture": None, "capture_done": threading.Event(),
        }  # fmt: skip
        self.shard.validator.video_reserved(self, video_id, path)
        return path.resolve()

    @_refusable(False)
    @_admitted
    def submit_video_file(
        self,
        video_id: str,
        frame_count: int | None = None,
        *,
        failure_reason: str | None = None,
        timing: VideoTiming | None = None,
    ) -> bool:
        """Report a closed MP4, or report that recording this view failed.

        Supply exactly one of ``frame_count`` (images written to the closed file; verified against the decoded
        count when the episode closes) or a nonblank ``failure_reason``. A failure releases the reservation,
        delivers ``video.capture_failed`` with the reason as its message, and blocks publication. Returns
        ``False`` when the file is missing (``video.missing``) or ``timing`` is malformed (``timing.invalid``);
        otherwise ``True``. A ``video_id`` with no reserved path or one already submitted, neither or both of
        ``frame_count`` and ``failure_reason``, a blank reason, an invalid count, or ``timing`` on a failure,
        raises ``UsageError``. ``timing`` (a
        :class:`~data_quality_toolkit.human1m.types.VideoTiming`) says what the MP4's presentation times mean;
        it is validated at every level and evaluated at ``capture`` and above, and omitting it leaves
        capture-timing assessments unknown.
        """
        self._usable()
        if not isinstance(video_id, str):
            raise UsageError("video_id must be a string")
        entry = self.videos.get(video_id)
        if entry is None:
            raise UsageError(f"{video_id} has no reserved path")
        if entry["frames"] is not None or entry["failed"]:
            raise UsageError(f"{video_id} was already submitted")
        if failure_reason is not None:
            if frame_count is not None:
                raise UsageError("supply a frame count or a failure_reason, not both")
            if not isinstance(failure_reason, str) or not failure_reason.strip():
                raise UsageError("failure_reason must be a nonempty string")
            if timing is not None:
                raise UsageError("timing applies to a successful submission")
            entry["failed"] = True
            self.shard.validator.video_closed(self, video_id, analyse=False)
            self.shard.emit(
                "video.capture_failed",
                failure_reason,
                phase="video",
                effect="publication_blocked",
                hard=True,
                episode=self,
                video_id=video_id,
            )
            return True
        if not checks.is_int(frame_count) or frame_count < 0:
            raise UsageError("supply a nonnegative integer frame_count or a failure_reason")
        if not entry["path"].is_file():
            raise self._refuse(
                "video.missing",
                f"{video_id} has no closed file at its reserved path",
                phase="video",
                video_id=video_id,
                path=str(entry["path"].relative_to(self.shard.staging)),
            )
        if timing is not None:
            if isinstance(timing, VideoTiming) and isinstance(timing.segments, Sequence):
                # A snapshot, so the caller may reuse its list after the call.
                timing = dataclasses.replace(timing, segments=tuple(timing.segments))
            problem = check_timing(timing, frame_count)
            if problem:
                self._flag("timing.invalid", problem, phase="video", video_id=video_id)
            else:
                entry["timing"] = timing
        entry["frames"] = frame_count
        self.shard.validator.video_closed(self, video_id, analyse=timing is not None)
        return True

    # -- subtasks ---------------------------------------------------------------------------------------------
    @_refusable(False)
    @_admitted
    def write_subtask(
        self, label: str, *, start: float, end: float, source_id: str, attributes: Mapping[str, Any] | None = None
    ) -> bool:
        """Record one completed annotation occurrence on the episode clock.

        ``start`` and ``end`` are finite seconds with ``0 <= start < end``; the interval includes ``start`` and
        excludes ``end``. ``attributes`` may only name columns declared in ``config.subtask_columns``; a wrong
        argument type or an undeclared column raises ``UsageError``. With no
        subtasks the episode is tier ``T1``; with any it is ``T1_T2`` and the occurrences must cover every
        observation without gaps or overlaps, which is checked when the episode closes. Returns ``False`` when the
        values were refused (finding ``subtask.invalid``), otherwise ``True``.
        """
        self._usable()
        if not isinstance(label, str) or not isinstance(source_id, str):
            raise UsageError("label and source_id must be strings")
        if not (checks.is_real(start) and checks.is_real(end)):
            raise UsageError("start and end must be numbers")
        if attributes is not None and not isinstance(attributes, Mapping):
            raise UsageError("attributes must be a mapping")
        unknown = set(attributes or {}) - set(self.shard.config.subtask_columns)
        if unknown:
            raise UsageError(f"attributes name columns not declared in config.subtask_columns: {sorted(unknown)}")
        problem = None
        if not label or not source_id:
            problem = "label and source_id must be nonempty"
        elif not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
            problem = "start must be finite and nonnegative, and end must exceed it"
        else:
            problem = tables.check_subtask_values(attributes or {}, self.shard.config.subtask_columns)
        if problem:
            raise self._refuse(
                "subtask.invalid",
                problem,
                phase="episode_close",
                source_id=source_id,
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
        return True

    # -- frames -----------------------------------------------------------------------------------------------
    @_refusable(None)
    @_admitted
    def begin_frame(
        self, frame_index: int, timestamp: float, *, source_timing: Mapping[str, Any] | None = None
    ) -> FrameWriter | None:
        """Reserve the next observation row and return its handle, or ``None`` if the call was refused.

        ``frame_index`` must be the next consecutive integer (starting at 0), or ``UsageError`` is raised: it
        numbers the writer's output rows, it is not a device sequence. ``timestamp`` must be a finite,
        nonnegative, strictly increasing number of seconds on the episode's data clock, or the call is refused
        (finding ``frame.timestamp``) and returns ``None``; a refusal consumes nothing. Raises
        ``BlockingIOError`` when the bounded buffer is full; nothing is consumed, so retry the same call. Only
        one frame is open at a time: beginning another raises ``UsageError``. ``source_timing`` maps each
        independently timed source to ``Measured(at)``, ``Interpolated(before, after)`` or ``None`` (observed
        unavailable); an omitted source is unknown. It is validated at every level and evaluated at ``capture``
        and above.
        """
        self._usable()
        located = {"frame_index": frame_index if checks.is_int(frame_index) else None}
        if self._frame is not None:
            raise UsageError("end the open frame before beginning another")
        if not checks.is_int(frame_index) or frame_index != self._next_frame:
            raise UsageError(f"expected frame_index {self._next_frame}")
        if not checks.is_real(timestamp):
            raise UsageError("timestamp must be a number")
        if not math.isfinite(timestamp) or timestamp < 0:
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
            self._flag("timing.invalid", problem, phase="observation", **located)
            # Only reached under ``warn``: keep the valid entries and drop each invalid one.
            source_timing = self._valid_timing(source_timing, float(timestamp), located)
        if not self.shard.reserve_slot():
            raise BlockingIOError("the observation buffer is full")
        self._frame = FrameWriter(self, frame_index, float(timestamp), dict(source_timing or {}))
        return self._frame

    def _valid_timing(self, source_timing: Any, timestamp: float, located: dict[str, Any]) -> dict[str, Any]:
        """The entries of ``source_timing`` that pass, reporting each further invalid one."""
        if not isinstance(source_timing, Mapping):
            return {}
        kept: dict[str, Any] = {}
        reported = 0  # the caller already reported the first invalid entry
        for key, entry in source_timing.items():
            problem = check_source_timing({key: entry}, timestamp)
            if problem is None:
                kept[key] = entry
                continue
            reported += 1
            if reported > 1:
                self._flag("timing.invalid", problem, phase="observation", **located)
        return kept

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

        Returns ``False`` when the immediate check failed (an open frame was abandoned) or, if it waited, a
        check of this episode blocked publication or the shard was discarded; otherwise ``True``. Without
        waiting, ``True`` does not mean the later checks passed.
        """
        if not isinstance(wait_for_validation, bool):
            raise UsageError("wait_for_validation must be a bool")
        if wait_for_validation:
            self.shard._refuse_on_writer_thread()
        immediate = self._end_episode()
        if not wait_for_validation:
            return immediate
        return self.shard._wait_for(self._validated) and immediate and not self.blocked

    @_admitted
    def _end_episode(self) -> bool:
        """Close input; False when an open frame had to be abandoned, which blocks publication."""
        self._usable()
        abandoned = self._frame is not None
        if self._frame is not None:
            index = self._frame.frame_index
            self._frame.discard()
            self.shard.emit(
                "frame.abandoned",
                f"frame {index} was begun and never ended",
                phase="episode_close",
                effect="publication_blocked",
                hard=True,
                episode=self,
                frame_index=index,
            )
        self._closed = True
        self.shard._open = None
        self.shard.submit(("episode", self))
        return not abandoned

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
                hard=True,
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
            except Exception as error:  # noqa: BLE001 - a rule must never break recording
                logger.exception("tracking rules failed")
                ok = False  # the rules will not see these rows, so publication must not pass without them
                self.shard.emit(
                    "writer.io_failed",
                    f"tracking rules could not take the rows: {type(error).__name__}: {error}",
                    phase="observation",
                    effect="publication_blocked",
                    hard=True,
                    episode=self,
                    frame_index=rows[0]["frame_index"],
                )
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

    def _refuse(self, code: str, message: str, **where: Any) -> Refused:
        return self.episode._refuse(code, message, phase="observation", frame_index=self.frame_index, **where)

    def _flag(self, code: str, message: str, **where: Any) -> None:
        self.episode._flag(code, message, phase="observation", frame_index=self.frame_index, **where)

    @_refusable(False)
    @_admitted
    def write(self, field: str, value: Any) -> bool:
        """Copy one numeric field into the open row.

        ``field`` is one of the ten schema names (camera position and rotation; per hand: joint positions,
        joint rotations, visibility mask, confidence) or a declared per-frame ``camera_extrinsics/T_<i>_<j>``
        feature. The value is copied, so the caller may reuse its buffer at once. Returns ``False`` for a
        refused value, which is not admitted, so the caller can write a corrected one; otherwise ``True``.
        An unknown field name or writing a field twice raises ``UsageError``.
        """
        if self._finished or self.episode.shard._cancelled:
            raise UsageError("the frame is finished or its shard was discarded")
        if not isinstance(field, str) or checks.field_spec(field, self.episode.shard.declared) is None:
            raise UsageError(f"unknown observation field {field!r}")
        if field in self.episode.unavailable:
            raise UsageError(f"{field} was declared unavailable for this episode and cannot be written")
        if field in self.fields:
            raise UsageError(f"{field} was already written")
        warn = self.episode.shard.warn
        checked = checks.check_value(field, value, self.episode.shard.declared, semantic=not warn)
        if isinstance(checked, str):
            raise self._refuse(
                "observation.invalid",
                checked,
                field=field if isinstance(field, str) else None,
                **checks.shape_evidence(field, value, self.episode.shard.declared),
            )
        if warn:
            problem = checks.semantic_problem(field, checked, self.episode.shard.declared)
            if problem:
                self._flag(
                    "observation.invalid",
                    problem,
                    field=field,
                    **checks.shape_evidence(field, value, self.episode.shard.declared),
                )
        self.fields[field] = checked
        return True

    def end(self, on_complete: Callable[[], None] | None = None, *, wait_for_validation: bool = False) -> bool:
        """Check the row is complete and enqueue it; returns immediately unless ``wait_for_validation``.

        With ``wait_for_validation=True`` the call also waits until this row is stored, every rule that reads
        it has run and every finding raised so far has been delivered to the handler. Do not wait from a
        handler or ``on_complete``. A refused row returns ``False`` before any wait and the frame stays open for
        correction. An accepted end closes the frame; it returns ``False`` only if it waited and a check of this
        row blocked publication (such as a failed write) or the shard was discarded, otherwise ``True``.
        Without waiting, ``True`` does not mean the row was stored or passed the later rules. In a ``with``
        block a refused end discards the frame on exit.

        ``on_complete()`` runs once on the writer thread after the row group holding this frame is flushed to
        the episode's staging file (handed to the operating system, not synced). It is not called when the
        write fails; that is reported as a finding. A missing or inconsistent field is refused and leaves the
        frame open.
        """
        shard = self.episode.shard
        if on_complete is not None and not callable(on_complete):
            raise UsageError("on_complete must be callable")
        if not isinstance(wait_for_validation, bool):
            raise UsageError("wait_for_validation must be a bool")
        if wait_for_validation:
            shard._refuse_on_writer_thread()
        try:
            waiter = self._end(on_complete, wait_for_validation)
        except Refused:
            return False
        if waiter is None:
            return True
        return shard._wait_for(waiter.event) and not waiter.failed

    @_admitted
    def _end(self, on_complete: Callable[[], None] | None, track: bool) -> _Waiter | None:
        if self._finished or self.episode.shard._cancelled:
            raise UsageError("the frame is finished or its shard was discarded")
        needed = {c.name for c in schema.SUPPLIED_COLUMNS if c.name not in self.episode.unavailable} | {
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
                self._flag("observation.invalid", error)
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
        self.discard()
