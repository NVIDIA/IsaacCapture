# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RecordingService: turns submitted samples into a checked, finalized on-disk episode.

A caller supplies numeric samples and decoded camera images; the service validates and
copies them into one bounded queue, a single episode worker writes them through the real
Zarr/MP4 backend, and ``stop_episode`` drains, seals, quality-checks and finalizes the
take. The service never sees where a sample came from.

Ownership rules (all work that touches files runs on one storage thread per episode):

* Every task is started through ``_own`` and retained until it ends.
* Every blocking storage call goes through ``_call``: the call belongs to the service, so
  cancelling a waiting caller (or hitting a deadline) abandons only the wait. The take stays
  busy (``in_flight``) until the call really ends, and recovery/discard are refused meanwhile.
* ``close`` waits against one absolute deadline and reports resources as released only when
  they really are; the session lock is held until then.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import datetime
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Collection, Coroutine, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from egocap.recording.capture_qc import (
    ALGORITHM_VERSION,
    QcDecision,
    decide,
    finalization_for,
    policy_to_dict,
    quality_attributes,
    with_synthetic_gate,
)
from egocap.recording.dataset_check import Outcome, QualityReport, report_from_dict, report_to_dict
from egocap.recording.episode_error_log import ERROR_LOG_FILENAME, log_episode_errors
from egocap.recording.episode_layout import (
    CALIBRATION_RECORD,
    FINALIZATION_KEEP,
    FINALIZATION_QUARANTINE,
    FINALIZATION_REMOVE,
    FINALIZATION_RETAIN,
    MANIFEST_DIR,
    MISPLACED_RECORD,
    SESSION_CONFIG_FILE,
    SESSION_LOCK_FILE,
    UNRESOLVED_PHASES,
    AlreadyPublished,
    EpisodeManifest,
    LockFileNotPlain,
    SessionLock,
    destination_path,
    episode_dir_names,
    fsync_dir,
    manifest_path,
    next_episode_index,
    quarantine_destination,
    quarantine_group,
    quarantine_location_problem,
    scan_manifests,
    write_json_atomic,
    write_manifest,
    write_yaml_atomic,
)
from egocap.recording.episode_store import validate_source_specs
from egocap.recording.produced_by import resolve_early as resolve_produced_by_early
from egocap.recording.produced_by import stamp as stamp_produced_by
from egocap.recording.route import (
    assign_output,
    claim_quarantine_group,
    discard_quarantine_claim,
    refresh_group_totals,
    resolve_studio,
)

from .models import (
    CloseResult,
    ConfigurationError,
    Disposition,
    EpisodeInfo,
    EpisodeResult,
    FrozenSessionError,
    NumericSample,
    PendingEpisode,
    PixelFormat,
    RecordingPhase,
    RecordingSnapshot,
    ServiceConfig,
    SessionInfo,
    SessionNotFoundError,
    SourceCounts,
    StateError,
    SubmissionResult,
    SubmissionStatus,
    ValidationError,
    VideoSample,
)
from .native_recorder import NativeFormat
from .output_scan import OutputScan
from .recorder import DataRecorder, EpisodeFormat, FormatInputsError, TakeContext
from .stage_clock import StageClock

logger = logging.getLogger(__name__)

#: An operation on a take (stop, recover, discard) that takes longer than this is logged as a warning, with its
#: stages: an operator waits that long before the next take.
_SLOW_OPERATION_SECONDS = 1.0

#: The phases in which a take needs the processor to itself: the checks of earlier takes wait them out.
_TAKE_NEEDS_THE_PROCESSOR = (RecordingPhase.STARTING, RecordingPhase.RECORDING, RecordingPhase.STOPPING)

_ENCODERS = ("opencv_mp4v", "ffmpeg_h264", "ffmpeg_h264_nvenc")
#: The numeric frame type of a source that declares none.
_DEFAULT_NUMERIC_FRAME_TYPE = "NumericFrame"


_INT64_MAX = 2**63 - 1


def _storable_sequence(sequence: int | None) -> int | None:
    """The sequence as stored: a value outside the non-negative int64 range is recorded as unknown."""
    return sequence if sequence is not None and 0 <= sequence <= _INT64_MAX else None


def _sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_file_atomic(source: Path, dest: Path) -> None:
    """Durably copy *source* to *dest*: temp file in the same directory, flush, fsync, atomic replace,
    directory fsync, temp removed on any failure."""
    directory = dest.parent
    fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=dest.stem + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(source.read_bytes())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, dest)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    fsync_dir(directory)


#: What the system's error number says about the recordings disk, in a word of this module's own.
_STORAGE_PROBLEMS = {
    errno.ENOSPC: "full",
    errno.EDQUOT: "quota",
    errno.EROFS: "read-only",
    errno.EACCES: "denied",
    errno.EPERM: "denied",
}


#: The recorder's note on a take during which its session's beat stopped for a reader's watch time or longer.
BEAT_STOPPED_NOTE = "session beat stopped during the take"
#: The note on a take whose data was being removed while one of its encoders could not be stopped: it was asked,
#: terminated and killed, and its process is still there. The data is kept, since a running encoder may still
#: write to it. A later discard tries the same again; what is sure to end it is a restart of this process.
ENCODER_STILL_RUNNING = "encoder still running after it was killed; data kept, restart the recorder"
#: The note kept on a take that was written under one set of checking rules and judged under another: the
#: recorder stopped between the two and the settings or the software were changed before it was finished.
JUDGED_LATER_NOTE = (
    "judged by later settings: they were changed after the take was recorded and before it was checked"
)


def _is_under(name: Any, root: str) -> bool:
    """Whether a file name carried by an error lies in ``root``, links resolved on both; False for no name."""
    if not isinstance(name, (str, bytes, os.PathLike)):
        return False
    path = os.path.realpath(os.fsdecode(name))
    return path == root or path.startswith(root + os.sep)


def storage_problem(exc: BaseException | None, output_root: Path | str) -> str | None:
    """Why the recordings disk refused a write, when that is what ``exc`` is: full, quota, read-only or denied.

    Only for a failure whose own file name lies under ``output_root``. The system's error number says what went
    wrong and the name says where: a place that is full or forbidden elsewhere (a calibration file, an encoder
    program, a temporary directory) is not the recordings disk, and neither is a failure that names no file.
    The failure and what it was raised from are looked at; an error that merely was being handled when another
    was raised is not. Decided from the number and the name, never from text, so that a caller can tell an
    operator the one fact that needs acting on. None for any other failure.
    """
    root = os.path.realpath(os.fspath(output_root))
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, OSError) and exc.errno in _STORAGE_PROBLEMS:
            if any(_is_under(name, root) for name in (exc.filename, exc.filename2)):
                return _STORAGE_PROBLEMS[exc.errno]
        exc = exc.__cause__
    return None


def _retained_rejection(session_path: Path, manifest: EpisodeManifest) -> bool:
    """Whether a take was rejected by the integrity check and its data is still on disk.

    Such a take is finished as far as recording goes, and it blocks nothing, but its data stays until someone
    removes it.
    """
    kept = manifest.storage_phase == "REJECTED" and manifest.finalization == FINALIZATION_RETAIN
    return kept and (session_path / manifest.pending_path).is_dir()


def _refusal(manifest: EpisodeManifest) -> tuple[str, list[str]] | None:
    """What the checks made of a checked take they refused, and why; ``None`` for a take kept unflagged."""
    integrity = list((manifest.quality or {}).get("issues", []))
    capture = list((manifest.capture_quality or {}).get("issues", []))
    if manifest.finalization == FINALIZATION_RETAIN:
        return "rejected", integrity
    if manifest.finalization == FINALIZATION_REMOVE:
        return "rejected", capture
    if manifest.finalization == FINALIZATION_QUARANTINE:
        return "quarantined", capture
    # Kept among the good takes, marked bad: a station that sets no takes apart.
    if manifest.qc_decision == QcDecision.FLAGGED_BAD.value:
        return "flagged", capture
    return None


def _from_output_root(reason: str, output_root: Path | str) -> str:
    """``reason`` with each path under the output root said from that root, so no place on this computer is named.

    Only an absolute root is taken off, and only where a path begins with it. A relative root names no place,
    and its text can be the start of a source's name (``out/pose``), which must stay as it is.
    """
    root = str(output_root)
    if not os.path.isabs(root):
        return reason
    # Not in the middle of a longer path or name, and only as a whole directory.
    prefix = rf"(?<![\w.\-/\\]){re.escape(root.rstrip('/' + os.sep))}[/{re.escape(os.sep)}]"
    return re.sub(prefix, "", reason)


def _layout_digest(config: ServiceConfig) -> str:
    """The configuration digest without the capture-QC policy: what the data layout alone depends on.

    The quarantine switch is left out with it: a checked take already recorded where it goes, so it finishes by
    that intent whatever the switch says later.
    """
    return _digest(replace(config, qc=replace(config.qc, capture=None), quarantine=False))


def _laid_out_as(manifest: EpisodeManifest, config: ServiceConfig, layout: str) -> bool:
    """Whether a take's record says its data is laid out as ``config`` lays data out; ``layout`` is that
    configuration's layout digest."""
    if manifest.layout_digest is not None:
        return manifest.layout_digest == layout
    # Written before the layout digest existed: only a take recorded with no capture policy has it as its
    # one digest. A sealed one recorded under a policy can still be told to match when nothing changed.
    if manifest.storage_phase == "CHECKED":
        return manifest.config_digest == layout
    return manifest.config_digest in (layout, _digest(config))


def _digest(config: ServiceConfig) -> str:
    """Stable digest of the parts of the configuration an episode's data layout depends on."""
    qc = asdict(config.qc)
    # What an exempt take may leave empty changes no take's layout, and leaving it out keeps every digest
    # written before the field existed.
    del qc["not_required_when_exempt"]
    # Which rows of a required source count as its data changes no layout either: a take whose every row holds
    # a pose is judged the same with the rule as without it.
    del qc["posed_rows"]
    if config.qc.capture is None:
        del qc["capture"]  # absent, not null, so a take recorded before capture QC existed keeps its digest
    else:
        qc["capture_algorithm_version"] = ALGORITHM_VERSION  # a changed algorithm is a changed configuration
        # Where the thresholds were read from is a record, not a rule: a defaults file edited without changing a
        # value must not make a take still to be judged look like one recorded under another policy.
        del qc["capture"]["source"]
    canonical = {
        **({"routing": True} if config.routing is not None else {}),  # routed or not; each take freezes its studio
        # Present only when on, so a take recorded before the switch existed keeps its digest.
        **({"quarantine": True} if config.quarantine else {}),
        # A frame type says how a source's fields are resampled, not how its data is laid out, so it is left out:
        # setting or changing one never makes a take recorded earlier look like a different configuration.
        "numeric": [{k: v for k, v in asdict(s).items() if k != "frame_type"} for s in config.numeric_sources],
        "video": [asdict(s) for s in config.video_sources],
        "qc": qc,
        "latency": config.latency,
        # An asset that only describes a session is left out by its own word, so that naming it strands no take.
        "calibration": [a.name for a in config.calibration_assets if a.in_configuration],
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


_NATIVE_FORMAT = NativeFormat()
#: The marker file, in the session's record directory, of a session written in a non-native format.
FORMAT_MARKER = "format.json"


class _Take:
    """One episode's mutable bookkeeping: its manifest, recorder, queue and work ownership."""

    def __init__(self, manifest: EpisodeManifest, sources: list[str], recorder: DataRecorder | None) -> None:
        """Create the bookkeeping for a take; ``recorder`` is None for an episode recovered from disk."""
        self.manifest = manifest
        self.recorder = recorder
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"episode-{manifest.episode_index}")
        self.queue: deque[NumericSample | VideoSample] = deque()
        self.wake = asyncio.Event()
        self.admission_closed = False
        # Sources their producer declared generated (mock or replayed); None until the caller says (see
        # set_episode_mock_sources), and the take then records no provenance rather than a guessed one.
        self.mock_sources: frozenset[str] | None = None
        self.accepted = dict.fromkeys(sources, 0)
        self.written = dict.fromkeys(sources, 0)
        # Per source: whether its accepted rows were one unbroken stretch (see note_continuity).
        self.continuity: dict[str, dict[str, Any]] = {}
        self.span: dict[str, list[float]] = {}
        self.worker: asyncio.Task[Any] | None = None
        self.operation_task: asyncio.Task[Any] | None = None
        self.operation = ""
        self.error: str | None = None
        # Timing evidence for this take (clock mappings and their quality), written to the kept episode's
        # attributes. Also saved in the manifest once the take is sealed or retained, so recovery restores it.
        self.timing: dict[str, Any] | None = None
        # The capture session behind this take (clock, effective configuration, streams, device status), likewise
        # saved in the manifest and written to the kept episode's attributes.
        self.capture_session: dict[str, Any] | None = None
        # What the take's calibration was read from, as its recorder states it (hashes, camera lag taken off);
        # saved in the manifest like the two above because the pending container does not outlive publication.
        self.calibration: dict[str, Any] | None = None
        self.released = recorder is None
        # True while the last attempt to stop the take's encoders by force, made because its data was being
        # removed, left one that could not be confirmed gone.
        self.unstoppable = False
        # How often the session's beat had stalled when this take began, and whether a stall was noted on it.
        self.beat_stalls = 0
        self.beat_noted = False
        # Work ownership: ``operating`` while a lifecycle operation owns the take,
        # ``in_flight`` while a storage call is running even if its waiter went away.
        self.operating = False
        self.in_flight = 0
        self.idle = asyncio.Event()
        self.idle.set()
        # Times the lifecycle operation under way and its stages, for the line logged when it ends.
        self.clock = StageClock()
        # Set once the take was handed over to be checked after its stop was answered: what its checks made
        # of it, as (result, error).
        self.verdict: asyncio.Future[tuple[Any, Exception | None]] | None = None
        # True once those checks left the take waiting to be recovered or discarded.
        self.left_waiting = False

    @property
    def episode_id(self) -> str:
        """The stable episode identity."""
        return self.manifest.episode_id

    def evidence_record(self) -> dict[str, Any] | None:
        """The timing evidence and capture session this take holds, as its manifest stores them, or None."""
        record = {
            name: value
            for name, value in (
                ("timing", self.timing),
                ("capture_session", self.capture_session),
                ("calibration", self.calibration),
            )
            if value is not None
        }
        return record or None

    def note_continuity(self, source: str, row: int, continuity: tuple[str, str | int] | None) -> None:
        """Record the continuity evidence of one accepted row of ``source``.

        The first row fixes the scope and identity; a later row with a different identity is a break at that row
        (rows are positions among the source's accepted rows, which equal its written rows once sealed). A row
        with no evidence, or one whose scope changes, makes the source's continuity unknown: a take cannot vouch
        for stretches it was never told about.
        """
        entry = self.continuity.setdefault(source, {"scope": None, "identity": None, "breaks": [], "known": True})
        if continuity is None:
            entry["known"] = False
            return
        scope, identity = continuity
        if entry["scope"] is None:
            entry["scope"], entry["identity"], entry["last"] = scope, identity, identity
            return
        if scope != entry["scope"]:
            entry["known"] = False
        elif identity != entry["last"]:
            entry["breaks"].append(row)
            entry["last"] = identity

    def continuity_record(self) -> dict[str, dict[str, Any]]:
        """The evidence for every source of the take, as stored in the manifest.

        A source that accepted no rows has no evidence and is recorded as unknown, never as an empty clean list.
        """
        unknown = {"scope": None, "identity": None, "breaks": [], "known": False}
        return {
            s: {k: v for k, v in self.continuity.get(s, unknown).items() if k != "last"} for s in self.accepted
        }

    def duration(self) -> float:
        """Maximum per-source capture-time span; never subtracts timestamps from different sources."""
        return max((last - first for first, last in self.span.values()), default=0.0)


class RecordingService:
    """Sample-to-files recorder; see the module docstring for the ownership rules."""

    def __init__(self, config: ServiceConfig, *, episode_format: EpisodeFormat | None = None) -> None:
        """Hold the configuration; nothing is opened and no task is started until ``open_session``.

        ``episode_format`` is the one format this service writes and recovers (native when omitted); a session is
        claimed for it when opened.
        """
        self._format = episode_format or _NATIVE_FORMAT
        # One detached snapshot: the caller may keep and mutate its own config (including nested dicts) freely.
        self._config = copy.deepcopy(config)
        # Which revision this software is takes a question to git: asked now, on a thread of its own, so that
        # opening a session never asks it where a take is waiting.
        resolve_produced_by_early()
        if self._config.qc.capture is not None:  # concrete camera rates: stored policy and digest never hold None
            resolved = self._config.qc.capture.resolved(self._config.video_sources)
            self._config = replace(self._config, qc=replace(self._config.qc, capture=resolved))
        config = self._config
        # Every configuration a take on disk may be laid out by, this one first, each with its layout digest.
        self._layouts = tuple(
            (c, _layout_digest(c))
            for c in (config, *(replace(config, numeric_sources=s) for s in config.earlier_numeric_sources))
        )
        # Set while no take is being started, recorded or stopped. The checks of earlier takes wait for it on
        # their own threads, so they never compete with a take for the processor.
        self._clear = threading.Event()
        # How long takes have kept the checks waiting so far, and since when one does now.
        self._busy_seconds = 0.0
        self._busy_since: float | None = None
        self._phase = RecordingPhase.IDLE
        # Takes sealed on disk whose checks have not ended, in the order they were stopped, the one task that
        # checks them in that order, and every such take's verdict by episode.
        self._checking: dict[str, _Take] = {}
        self._checker: asyncio.Task[Any] | None = None
        self._verdicts: dict[str, asyncio.Future[tuple[Any, Exception | None]]] = {}
        self._session: SessionInfo | None = None
        self._lock: SessionLock | None = None
        self._take: _Take | None = None
        self._pending: dict[str, PendingEpisode] = {}
        # Episodes the integrity check rejected whose data is still on disk: resolved, so they block nothing, and
        # listed so that their data can be removed with discard_pending.
        self._rejected_kept: dict[str, PendingEpisode] = {}
        self._retained: dict[str, _Take] = {}
        self._last_result: EpisodeResult | None = None
        self._issues: list[str] = []
        self._tasks: set[asyncio.Task[Any]] = set()
        self._start_task: asyncio.Task[Any] | None = None
        self._blocking: list[str] = []
        self._closing = False
        self._close_task: asyncio.Task[CloseResult] | None = None
        self._fatal_error: str | None = None
        self._source_kinds = {s.name: "numeric" for s in config.numeric_sources}
        self._source_kinds.update({s.name: "video" for s in config.video_sources})
        self._numeric = {s.name: s for s in config.numeric_sources}
        self._video = {s.name: s for s in config.video_sources}

    @property
    def _phase(self) -> RecordingPhase:
        """The phase of the session and of its current take."""
        return self._phase_now

    @_phase.setter
    def _phase(self, phase: RecordingPhase) -> None:
        """Enter ``phase``, and hold or release the checks of earlier takes with it."""
        self._phase_now = phase
        if phase in _TAKE_NEEDS_THE_PROCESSOR:
            if self._busy_since is None:
                self._busy_since = time.monotonic()
            self._clear.clear()
            return
        if self._busy_since is not None:
            self._busy_seconds += time.monotonic() - self._busy_since
            self._busy_since = None
        self._clear.set()

    def _kept_waiting(self) -> float:
        """Seconds that takes have kept the checks of earlier takes waiting, up to now."""
        now = time.monotonic() - self._busy_since if self._busy_since is not None else 0.0
        return self._busy_seconds + now

    def _stand_aside(self) -> None:
        """Block the calling thread while a take is being started, recorded or stopped.

        Called by a check before each frame it decodes. A process that is ending without having closed the
        service must not be held here for good, so the wait looks up from time to time.
        """
        while not self._clear.wait(0.5):
            if not threading.main_thread().is_alive():
                raise RuntimeError("the process is ending")

    # -- public API ---------------------------------------------------------------

    async def open_session(self, session_id: str | None = None) -> SessionInfo:
        """Validate the configuration, lock and scan the session, and return where it lives.

        With ``session_id`` an existing session directory is reopened so its pending
        episodes can be recovered or discarded; otherwise a new session is created.
        """
        return await self._run(self._open_impl(session_id))

    async def start_episode(
        self,
        task: str,
        operator: str = "",
        task_details: str = "",
        *,
        exempt_from_capture_checks: bool = False,
        practice: bool = False,
    ) -> EpisodeInfo:
        """Allocate an episode, open real writers, and return only once samples can be admitted.

        ``exempt_from_capture_checks`` starts a take the capture checks never judge (a calibration recording,
        which holds still or covers a lens on purpose): it is checked for storage integrity only, finalized as
        kept with the decision SKIPPED, and its metadata says it was exempt. It is the caller's own decision,
        made in its code; an ordinary take never sets it.

        Whether the capture was synthetic is not asked here: the caller names the generated sources with
        :meth:`set_episode_mock_sources`, and the take records, once sealed, whether any of them wrote a row.

        ``practice`` marks a take recorded in a batch its operator started as practice. It is written into the
        take's record and its metadata, and changes nothing else here: the take is recorded, checked and
        finalized like any other. Whoever delivers recordings reads the mark and leaves the take where it is.
        """
        return await self._run(
            self._start_impl(task, operator, task_details, exempt_from_capture_checks, practice)
        )

    def submit_sample(self, episode_id: str, sample: NumericSample | VideoSample) -> SubmissionResult:
        """Validate, copy and enqueue one sample without waiting.

        FULL means the queue is at ``queue_capacity`` and nothing was consumed: the caller must wait and resubmit
        the same sample (see ``ServiceConfig.queue_capacity`` for the memory bound and what ignoring FULL costs).
        """
        take = self._take
        if take is None or take.episode_id != episode_id:
            raise StateError(f"no active episode {episode_id!r}")
        if self._phase is not RecordingPhase.RECORDING or take.admission_closed or self._closing:
            raise StateError(f"episode {episode_id!r} is not admitting samples ({self._phase.value})")
        self._validate(sample)
        if len(take.queue) >= self._config.queue_capacity:
            return SubmissionResult(SubmissionStatus.FULL, sample.source, None)
        copied = self._copy(sample)  # the only fallible step: finish it before any bookkeeping changes
        index = take.accepted[sample.source]
        take.accepted[sample.source] = index + 1
        # Evidence is noted for the accepted row only, never for an offer that came back FULL and will be retried.
        take.note_continuity(sample.source, index, sample.continuity)
        take.queue.append(copied)
        take.wake.set()
        return SubmissionResult(SubmissionStatus.ACCEPTED, sample.source, index)

    async def stop_episode(self, episode_id: str, *, wait_for_verdict: bool = True) -> EpisodeResult:
        """Drain accepted samples, finish files, check quality, then finalize or retain; repeats join one stop.

        With ``wait_for_verdict`` false the call returns as soon as the take is sealed on disk (written out,
        encoders released, files synced, its record saying SEALED), with the disposition CHECKING, and the
        session can record again at once. The take's checks then run in the background, after those of the
        takes stopped before it and only while no take is being started, recorded or stopped;
        :meth:`episode_verdict` returns what they made of it. A take that could not be sealed is answered as
        it always was.
        """
        if episode_id in self._verdicts:
            # Sealed already: a repeat is answered as the first was until the verdict is in, or waits for it.
            handed_over = self._checking.get(episode_id)
            if handed_over is None or wait_for_verdict:
                return await self.episode_verdict(episode_id)
            return self._result(handed_over, Disposition.CHECKING, tuple(handed_over.manifest.issues))
        last = self._last_result
        if self._take is None and last is not None and last.episode_id == episode_id:
            return last
        take = self._active(episode_id, "stop")
        if take.operation == "stop":
            return await self._join(take)
        if take.operation:
            raise StateError(f"episode {episode_id!r} already has a {take.operation} in progress")
        return await self._begin(take, "stop", self._stop_impl(take, wait_for_verdict))

    async def episode_verdict(self, episode_id: str) -> EpisodeResult:
        """What the checks made of a take whose stop was answered CHECKING, once they have ended.

        The same result a stop that waited would have returned. Cancelling the caller does not stop the checks.
        """
        verdict = self._verdicts.get(episode_id)
        if verdict is None:
            raise StateError(f"episode {episode_id!r} was not handed over to be checked")
        await asyncio.wait({verdict})
        result, error = verdict.result()
        if error is not None:
            raise error
        return result

    def checking_episodes(self) -> tuple[str, ...]:
        """The takes sealed on disk whose checks have not ended, in the order they will be checked."""
        return tuple(self._checking)

    def set_episode_mock_sources(self, episode_id: str, sources: Iterable[str]) -> None:
        """Name the sources of the active episode that their producer declared generated (mock or replayed).

        Same contract as :meth:`set_episode_timing`: call before ``stop_episode`` or ``interrupt_episode``. The
        sealed take records ``synthetic_capture`` true when any of these wrote a row, false otherwise.
        """
        self._active(episode_id, "set mock sources").mock_sources = frozenset(sources)

    def set_episode_timing(self, episode_id: str, timing: dict[str, Any]) -> None:
        """Attach timing evidence (JSON-serializable) to the active episode; it is written with its attributes.

        Call before ``stop_episode`` or ``interrupt_episode``. It replaces any earlier value and raises
        ``StateError`` if the episode is not the active one. It is saved in the manifest once the take is sealed or
        retained, so a recovered take keeps it; a take recovered from a manifest without it has none.
        """
        # Stored as the manifest will read it back: a value that cannot be written (or has keys that cannot be
        # sorted once written) must fail or be normalized here, not while the take is finalizing.
        timing = json.loads(json.dumps(timing))
        self._active(episode_id, "set timing").timing = timing

    def set_episode_capture_session(self, episode_id: str, facts: dict[str, Any]) -> None:
        """Attach the capture session's facts (JSON-serializable) to the active episode's attributes.

        Same contract as :meth:`set_episode_timing`: call before ``stop_episode`` or ``interrupt_episode``; it
        replaces any earlier value, is saved in the manifest once the take is sealed or retained, and raises
        ``StateError`` if the episode is not the active one.
        """
        facts = json.loads(json.dumps(facts))  # as for the timing: stored as the manifest will read it back
        self._active(episode_id, "set capture session").capture_session = facts

    async def discard_episode(self, episode_id: str) -> EpisodeResult:
        """Close admission, settle all work, and delete only this episode's unfinished output."""
        take = self._active(episode_id, "discard")
        if take.operation == "discard":
            return await self._join(take)
        if take.operation:
            raise StateError(f"episode {episode_id!r} already has a {take.operation} in progress")
        return await self._begin(take, "discard", self._discard_impl(take))

    async def interrupt_episode(self, episode_id: str, reason: str) -> EpisodeResult:
        """Close admission and RETAIN the take's partial output as recovery-required, with
        ``reason`` as its diagnostic -- for a failure in the external pipeline feeding
        ``submit_sample`` (lost/dropped samples, a conversion error) that the service itself
        has no way to detect, as opposed to a write failure the service already reports and
        retains on its own. Never deletes anything -- unlike ``discard_episode``, which is for
        a deliberate, explicit "throw this take away" decision, not a pipeline-caused failure
        whose data may still be partially usable. Repeated interruption for the same take joins
        its existing work; it cannot interrupt a replacement take or race an already-owned
        finish step."""
        take = self._active(episode_id, "interrupt")
        if take.operation == "interrupt":
            return await self._join(take)
        if take.operation:
            raise StateError(f"episode {episode_id!r} already has a {take.operation} in progress")
        return await self._begin(take, "interrupt", self._interrupt_impl(take, reason))

    def pending_episodes(self) -> tuple[PendingEpisode, ...]:
        """Unresolved episodes found on disk (or retained after a failure), in index order."""
        return tuple(sorted(self._pending.values(), key=lambda p: p.episode_index))

    def retained_rejections(self) -> tuple[PendingEpisode, ...]:
        """Episodes of the open session that the integrity check rejected and whose data is still on disk.

        They are resolved and block nothing; ``discard_pending`` removes one's data. In index order.
        """
        return tuple(sorted(self._rejected_kept.values(), key=lambda p: p.episode_index))

    async def recover_episode(self, episode_id: str) -> EpisodeResult:
        """Resume the safe disk step of a sealed/checked pending episode; ambiguous writes are refused."""
        take = self._pending_take(episode_id, "recovering")
        m = take.manifest
        if m.storage_phase == "REJECTED":
            raise StateError(
                f"episode {episode_id!r} was rejected by the integrity check, so it cannot be recovered; "
                "discard_pending removes its data"
            )
        if m.storage_phase == "WRITING":
            raise StateError(
                f"episode {episode_id!r} is still marked WRITING, so its completeness is unknown and it cannot be "
                "recovered; discard it with discard_pending and record again"
            )
        if m.discard_requested:
            raise StateError(
                f"a discard of episode {episode_id!r} was started, so its data may be incomplete and it cannot be "
                "recovered; discard it again with discard_pending"
            )
        if not self._same_configuration(m):
            raise StateError(f"episode {episode_id!r} was recorded with a different configuration")
        if m.finalization == FINALIZATION_QUARANTINE:
            # Said before anything is tried: a rename into a folder that cannot take it would only fail again.
            problem = quarantine_location_problem(Path(self._config.output_root), m.session_id)
            if problem is not None:
                raise StateError(
                    f"episode {episode_id!r} cannot be set aside: the quarantine location {problem}; "
                    "the take was left as it is"
                )
        take.error = None
        return await self._begin(take, "recover", self._finish_impl(take))

    async def discard_pending(self, episode_id: str) -> EpisodeResult:
        """Remove one pending episode's unfinished output once nothing is working on it.

        Also removes the kept data of an episode the integrity check rejected (see ``retained_rejections``).
        """
        take = self._pending_take(episode_id, "discarding")
        return await self._begin(take, "discard", self._discard_impl(take))

    def pending_under_output_root(
        self,
        *,
        skip_session: str | None = None,
        scan: OutputScan | None = None,
        stations: Collection[str] | None = None,
    ) -> tuple[PendingEpisode, ...]:
        """Unresolved episodes in the sessions this station recorded under the output root, as this
        configuration would find them on reopening each one, without opening any.

        For a caller that lists what was left behind by earlier sessions (after a restart, say) so an operator
        can recover or discard it; resolving one still means opening its session. ``stations`` is every name
        the station has had (by default this configuration's own): a session is listed when the name frozen in
        it is one of them or when it carries none. A session some recorder has open is left out, by its lock
        where that reaches and by its beat everywhere (see :class:`OutputScan`): its takes are that recorder's.
        A record found in a session directory it was not written for is listed as ``misplaced``. An entry of
        the output that cannot be read is passed over. ``skip_session`` leaves out a session the caller already
        has open.

        ``scan`` carries what earlier reads learned, and it is what tells an open session from an abandoned
        one: with the same ``scan``, a take is listed from the second read on, once two looks far enough apart
        found its session's beat unchanged. Without one this is a single look with no waiting (the watch time
        is zero): only the lock is asked, and every session is read. Read-only and blocking: call it off the
        event loop.
        """
        scan = scan if scan is not None else OutputScan(watch_seconds=0.0)
        label = self._config.station_label
        names = stations if stations is not None else ((label,) if label else ())
        left = scan.read(Path(self._config.output_root), names, skip_session=skip_session)
        return tuple(
            self._pending_record(
                item.manifest,
                item.session_path / item.manifest.pending_path,
                found_in=item.session_path if item.misplaced else None,
            )
            for item in left
        )

    def snapshot(self) -> RecordingSnapshot:
        """Immutable facts about the session, current episode, counts, last result and pending data."""
        take = self._take
        info = None
        counts: tuple[SourceCounts, ...] = ()
        if take is not None:
            m = take.manifest
            info = EpisodeInfo(m.session_id, m.episode_id, m.episode_index, self._root(m.pending_path))
            counts = self._counts(take)
        issues = [*self._issues, *([self._fatal_error] if self._fatal_error else [])]
        silent = self.beat_silence()
        if silent is not None:
            issues.append(
                f"the session's beat has not been written for {silent:.0f}s: where its lock does not reach, "
                "another recorder may take this session for one nobody has open"
            )
        return RecordingSnapshot(
            self._session, self._phase, info, counts, self._last_result, self.pending_episodes(), tuple(issues)
        )

    def beat_silence(self) -> float | None:
        """How long the open session's beat has been missing, once that is long enough to mislead a reader.

        The beat is what tells a reader on another machine that this session is open (see ``SessionLock``). The
        recorder cannot make a stalled disk take it, but it can know: seconds since the last beat was written,
        when a reader may by now have taken the session for closed; None while the beat is kept and with no
        session open. A caller that shows an operator the recorder's state shows this.
        """
        return self._lock.silence() if self._lock is not None else None

    def _note_beat(self, take: _Take) -> None:
        """Note on a take, once, that the session's beat stopped while the take was recorded or finished.

        The take may then have looked abandoned to another machine. The note goes into the take's record with
        the next checkpoint and into its result.
        """
        if self._lock is None or take.beat_noted:
            return
        if self._lock.stalls > take.beat_stalls or self._lock.silence() is not None:
            take.beat_noted = True
            take.manifest.issues = [*take.manifest.issues, BEAT_STOPPED_NOTE]

    async def close(self) -> CloseResult:
        """Stop admitting samples and settle owned work within one deadline; report whether all was released."""
        if self._close_task is None:
            self._close_task = self._own(self._close_impl(), "close")
        task = self._close_task
        await asyncio.wait({task})
        return task.result()

    # -- validation and copying ---------------------------------------------------

    def _validate(self, sample: NumericSample | VideoSample) -> None:
        """Reject, with a specific error, any sample that does not match its declared source schema."""
        if not isinstance(sample, NumericSample | VideoSample):
            raise ValidationError(f"unsupported sample type {type(sample).__name__}")
        kind = self._source_kinds.get(sample.source)
        if kind is None:
            raise ValidationError(f"unknown source {sample.source!r}")
        for stamp in (sample.capture_time, sample.receive_time):
            if not isinstance(stamp, int | float) or not np.isfinite(stamp):
                raise ValidationError(f"{sample.source}: timestamps must be finite numbers")
        # Continuity evidence is stored in the manifest as JSON, so its shape is checked before any bookkeeping
        # changes: a malformed value must leave the counters, the queue and the evidence untouched.
        evidence = sample.continuity
        if evidence is not None:
            valid = (
                isinstance(evidence, tuple)
                and len(evidence) == 2
                and isinstance(evidence[0], str)
                and isinstance(evidence[1], str | int)
                and not isinstance(evidence[1], bool)
            )
            if not valid:
                raise ValidationError(
                    f"{sample.source}: continuity must be a (scope, identity) pair of str and str|int"
                )
        sequence = sample.source_sequence
        # The type is checked here; a value outside the storable range is metadata gone wrong, not a reason to
        # fail the take, so ``_copy`` records it as unknown.
        if sequence is not None and (not isinstance(sequence, int) or isinstance(sequence, bool)):
            raise ValidationError(f"{sample.source}: source_sequence must be an integer or None")
        if isinstance(sample, NumericSample):
            if kind != "numeric":
                raise ValidationError(f"{sample.source} is a video source")
            declared = {f.name: f for f in self._numeric[sample.source].fields}
            if set(sample.fields) != set(declared):
                raise ValidationError(f"{sample.source}: fields {sorted(sample.fields)} != {sorted(declared)}")
            for name, field_spec in declared.items():
                value = np.asarray(sample.fields[name])
                if value.shape != field_spec.shape or value.dtype != np.dtype(field_spec.dtype):
                    raise ValidationError(
                        f"{sample.source}/{name}: {value.dtype}{value.shape} "
                        f"!= {field_spec.dtype}{field_spec.shape}"
                    )
        else:
            if kind != "video":
                raise ValidationError(f"{sample.source} is a numeric source")
            spec = self._video[sample.source]
            if not isinstance(sample.pixel_format, PixelFormat):
                raise ValidationError(f"{sample.source}: pixel_format must be a PixelFormat")
            image = sample.image
            if image.dtype != np.uint8 or image.shape != (spec.height, spec.width, 3):
                raise ValidationError(
                    f"{sample.source}: image {image.dtype}{image.shape} != uint8{(spec.height, spec.width, 3)}"
                )
            if spec.intrinsics:
                if sample.intrinsics is None:
                    raise ValidationError(f"{sample.source}: 3x3 intrinsics required")
                try:
                    matrix = np.asarray(sample.intrinsics, dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    raise ValidationError(f"{sample.source}: intrinsics must be numeric: {exc}") from exc
                if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                    raise ValidationError(f"{sample.source}: intrinsics must be a finite 3x3 matrix")
            elif sample.intrinsics is not None:
                raise ValidationError(f"{sample.source}: intrinsics not declared for this source")

    @staticmethod
    def _copy(sample: NumericSample | VideoSample) -> NumericSample | VideoSample:
        """Copy mutable arrays once so the caller may reuse its buffers after submission."""
        if isinstance(sample, NumericSample):
            return NumericSample(
                sample.source,
                float(sample.capture_time),
                float(sample.receive_time),
                {k: np.array(v, copy=True) for k, v in sample.fields.items()},
                sample.continuity,
                _storable_sequence(sample.source_sequence),
            )
        intrinsics = (
            None if sample.intrinsics is None else np.array(sample.intrinsics, dtype=np.float64, copy=True)
        )
        return VideoSample(
            sample.source,
            np.array(sample.image, copy=True),
            sample.pixel_format,
            float(sample.capture_time),
            float(sample.receive_time),
            intrinsics,
            sample.continuity,
            _storable_sequence(sample.source_sequence),
        )

    # -- task and call ownership --------------------------------------------------

    def _own(self, work: Coroutine[Any, Any, Any], name: str | None = None) -> asyncio.Task[Any]:
        """Start ``work`` as a task the service retains until it ends; an escaping exception is a defect."""
        try:
            task = asyncio.get_running_loop().create_task(work, name=name)
        except RuntimeError:
            work.close()
            raise
        self._tasks.add(task)
        task.add_done_callback(self._on_task_finished)
        return task

    def _on_task_finished(self, task: asyncio.Task[Any]) -> None:
        """Forget a finished task; an exception that escaped it is a service defect and stops admission."""
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            error = task.exception()
            logger.error("recording service defect: %s", error, exc_info=error)
            self._fatal_error = f"service failure: {error}"
            self._closing = True

    async def _run(self, work: Coroutine[Any, Any, Any]) -> Any:
        """Run lifecycle ``work`` as an owned task; cancelling the caller does not cancel the work."""
        task = self._own(self._outcome(work))
        await asyncio.wait({task})
        value, error = task.result()
        if error is not None:
            raise error
        return value

    @staticmethod
    async def _outcome(work: Awaitable[Any]) -> tuple[Any, Exception | None]:
        """Return a failure as a value so the owning task never ends with an unobserved exception."""
        try:
            return await work, None
        except Exception as exc:  # noqa: BLE001 - re-raised to the waiting caller by the awaiting side
            return None, exc

    async def _begin(self, take: _Take, name: str, work: Coroutine[Any, Any, EpisodeResult]) -> EpisodeResult:
        """Start a lifecycle operation on the take as an owned task and wait for its result."""
        take.operation = name
        take.clock = StageClock()
        # The admission barrier is one synchronous step: no sample can be accepted after the command.
        take.admission_closed = True
        take.operating = True
        take.idle.clear()
        take.operation_task = self._own(self._operate(take, work), f"{name}-{take.episode_id}")
        return await self._join(take)

    async def _operate(
        self, take: _Take, work: Coroutine[Any, Any, EpisodeResult]
    ) -> tuple[Any, Exception | None]:
        """Run a lifecycle operation holding the take busy; return its result or error."""
        try:
            result, error = await self._outcome(work)
        finally:
            # Where the time of ending a take went: an operator waits for it before the next take.
            take.clock.log(logger, _SLOW_OPERATION_SECONDS, f"episode {take.episode_id}: {take.operation}")
            take.operating = False
            take.operation = ""
            self._refresh_idle(take)
        if error is None:
            self._last_result = result
        return result, error

    async def _join(self, take: _Take) -> EpisodeResult:
        """Wait for the take's lifecycle operation and return its result (the same one for every joiner)."""
        task = take.operation_task
        assert task is not None
        await asyncio.wait({task})
        value, error = task.result()
        if error is not None:
            raise error
        return value

    def _refresh_idle(self, take: _Take) -> None:
        """The take is idle exactly when no operation owns it and no storage call is still running."""
        if not take.operating and take.in_flight == 0:
            take.idle.set()

    def _call_finished(self, take: _Take, work: Coroutine[Any, Any, Any], call: asyncio.Task[Any]) -> None:
        """A storage call really ended: the take may become idle."""
        if call.cancelled():
            work.close()
        take.in_flight -= 1
        self._refresh_idle(take)

    async def _call(self, take: _Take, fn: Callable[..., Any], *args: Any) -> Any:
        """Run ``fn`` on the take's storage thread as a service-owned call; a cancelled waiter never cancels it."""
        loop = asyncio.get_running_loop()
        work = self._outcome(loop.run_in_executor(take.executor, fn, *args))
        take.in_flight += 1
        take.idle.clear()
        try:
            call = self._own(work)
        except BaseException:
            take.in_flight -= 1
            work.close()
            raise
        call.add_done_callback(lambda done: self._call_finished(take, work, done))
        await asyncio.wait({call})
        value, error = call.result()
        if error is not None:
            raise error
        return value

    # -- open and start -----------------------------------------------------------

    def _validate_config(self) -> None:
        """Refuse a configuration that cannot be recorded with, before any effect."""
        cfg = self._config
        names = [s.name for s in cfg.numeric_sources] + [s.name for s in cfg.video_sources]
        if not names:
            raise ConfigurationError("at least one source must be configured")
        if len(set(names)) != len(names):
            raise ConfigurationError(f"duplicate source names: {names}")
        for name in names:
            if not name or "/" in name or "\\" in name or name.startswith("."):
                raise ConfigurationError(f"source name {name!r} is not a safe path component")
        missing = [s for s in cfg.qc.required_sources if s not in names]
        if missing:
            raise ConfigurationError(f"required sources not configured: {missing}")
        # Only a required source can be let off; any other name is a typing mistake that would let off nothing.
        unknown = [s for s in cfg.qc.not_required_when_exempt if s not in cfg.qc.required_sources]
        if unknown:
            raise ConfigurationError(f"sources not required of an exempt take are not required sources: {unknown}")
        for name, layouts in cfg.earlier_layouts.items():
            if name not in {s.name for s in cfg.numeric_sources} or any(spec.name != name for spec in layouts):
                raise ConfigurationError(f"earlier layouts of {name!r} must declare that numeric source")
        stacks = {
            (spec.name, f.name)
            for spec in cfg.numeric_sources
            for f in spec.fields
            if len(f.shape) == 3 and tuple(f.shape[-2:]) == (4, 4)
        }
        for source, fields in cfg.qc.posed_rows:
            if source not in cfg.qc.required_sources:
                raise ConfigurationError(
                    f"rows with a pose are asked of {source!r}, which is not a required source"
                )
            # Only a stack of transforms has a row with no pose in it; any other field would count every row.
            wrong = [f for f in fields if (source, f) not in stacks]
            if wrong or not fields:
                raise ConfigurationError(f"{source}: rows with a pose need joint-stack fields, not {wrong}")
        if cfg.routing is not None and (problems := cfg.routing.problems()):
            raise ConfigurationError("routing: " + "; ".join(problems))
        try:  # first, so the capture checks below only ever see well-formed source declarations
            validate_source_specs(cfg.numeric_sources, cfg.video_sources)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        if cfg.qc.capture is not None:
            problems = cfg.qc.capture.problems(cfg.numeric_sources, cfg.video_sources)
            # A pose stream that is not a required source may be empty, and an empty stream cannot freeze.
            problems += [
                f"pose stream source {source!r} must be a required source"
                for source in dict.fromkeys(s for s, _ in cfg.qc.capture.pose_streams)
                if source not in cfg.qc.required_sources
            ]
            if problems:
                raise ConfigurationError("capture QC: " + "; ".join(problems))
        for vspec in cfg.video_sources:
            if vspec.encoder not in _ENCODERS:
                raise ConfigurationError(f"{vspec.name}: unknown encoder {vspec.encoder!r}")
            if vspec.width <= 0 or vspec.height <= 0 or vspec.fps <= 0:
                raise ConfigurationError(f"{vspec.name}: width, height and fps must be positive")
        if cfg.queue_capacity <= 0 or cfg.close_deadline_seconds <= 0:
            raise ConfigurationError("queue_capacity and close_deadline_seconds must be positive")
        for source, seconds in (cfg.latency or {}).items():
            if source not in names:
                raise ConfigurationError(f"latency names an unknown source {source!r}")
            if (
                isinstance(seconds, bool)
                or not isinstance(seconds, int | float)
                or not 0 <= seconds < float("inf")
            ):
                raise ConfigurationError(f"latency for {source!r} must be a finite number of seconds >= 0")
        asset_names = [a.name for a in cfg.calibration_assets]
        if len(set(asset_names)) != len(asset_names):
            raise ConfigurationError(f"duplicate calibration asset names: {asset_names}")
        for asset in cfg.calibration_assets:
            if not asset.name or Path(asset.name).name != asset.name or asset.name.startswith("."):
                raise ConfigurationError(f"calibration asset name {asset.name!r} is not a safe file name")
            if asset.name in names or asset.name.startswith("episode_") or asset.name == SESSION_CONFIG_FILE:
                raise ConfigurationError(f"calibration asset name {asset.name!r} collides with recorded data")
            # The failure log is appended to in the session and stays on the station; an asset is frozen and
            # uploaded. Whatever its case: a disk that ignores case gives both spellings the one file.
            if asset.name.casefold() == ERROR_LOG_FILENAME:
                raise ConfigurationError(f"calibration asset name {asset.name!r} is the session's failure log")

    async def _open_impl(self, session_id: str | None) -> SessionInfo:
        """Lock the session directory, scan its manifests and publish the pending set."""
        if self._closing or self._phase is RecordingPhase.CLOSED:
            raise StateError("service is closed")
        if self._session is not None:
            raise StateError("a session is already open")
        self._validate_config()
        root = Path(self._config.output_root)
        root.mkdir(parents=True, exist_ok=True)
        is_new = session_id is None
        if is_new:
            # A session about to record is refused here, not at its first bad take. One reopened to resolve what
            # it left behind is not: its takes can still be discarded, whatever the quarantine folder looks like.
            self._require_quarantine_location(None)
            for asset in self._config.calibration_assets:
                if asset.required and not Path(asset.path).is_file():
                    raise ConfigurationError(
                        f"required calibration asset {asset.name!r} not found at {asset.path}"
                    )
            session_id = f"session_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}"
            path = root / session_id
            path.mkdir()
        else:
            path = root / session_id
            if "/" in session_id or session_id.startswith(".") or not path.is_dir():
                raise SessionNotFoundError(f"no session {session_id!r} under {root}")
        try:
            self._lock = SessionLock(path)
        except BlockingIOError as exc:
            raise StateError(f"session {session_id!r} is owned by another recorder") from exc
        except LockFileNotPlain as exc:
            # Nothing is recorded into a session whose lock leads elsewhere: no reader would see it held.
            raise StateError(
                f"session {session_id!r} cannot be opened: its lock file is a link, a folder or a file with a "
                "second name; put an ordinary file there, or remove it, and open the session again"
            ) from exc
        self._session = SessionInfo(session_id, root, path)
        claimed_existing = False
        try:
            # A session claimed while empty is set up exactly like a new one (assets are copied in, not verified).
            claimed_existing = self._claim_format(path, is_new)
            fresh = is_new or claimed_existing
            self._prepare_session_assets(path, fresh)
        except Exception:
            try:
                if claimed_existing:
                    # Undo only the claim, so the session stays as empty and unclaimed as it was found.
                    (path / MANIFEST_DIR / FORMAT_MARKER).unlink(missing_ok=True)
                if is_new:
                    # Roll back only the directory this call created. New session ids are unique and random, so
                    # no other opener is using this path; removal starts while the lock is still held (rmtree
                    # itself unlinks the lock file partway, so the lock is not what protects the rollback).
                    shutil.rmtree(path, ignore_errors=True)
            finally:
                self._lock.release()
                self._lock, self._session = None, None
            raise
        manifests, problems = scan_manifests(path)
        self._issues.extend(problems)
        self._blocking = list(problems)
        for manifest in manifests:
            if manifest.storage_phase in UNRESOLVED_PHASES:
                self._add_pending(manifest)
            elif _retained_rejection(path, manifest):
                self._rejected_kept[manifest.episode_id] = self._pending_record(
                    manifest, path / manifest.pending_path
                )
        return self._session

    def _claim_format(self, path: Path, is_new: bool) -> bool:
        """Bind the session to this service's one format, or refuse it before anything is changed.

        A non-native session carries a marker (``manifest/format.json``); a session without one is native. The
        rules, for a service of a non-native format:

        - A new session is claimed: the marker is written before anything else is recorded in it.
        - An existing session with a marker is accepted only if the marker names this format, else refused.
        - An existing session with no marker is native and refused, EXCEPT when it is empty (see
          :meth:`_is_empty`). The marker is written after the directory is created, so a crash between the two
          leaves an empty, markerless directory; nothing in it is native data, so claiming it loses nothing and
          keeps the crash from leaving a session that no Human-1M service could ever use.
        - A native service never claims anything; an empty markerless session stays native for it.
        - An unreadable marker always refuses the session.

        Returns True when an existing session was claimed (empty, now marked), so the caller sets it up like a
        new one. A new session returns False: the caller already knows it is new.
        """
        marker = path / MANIFEST_DIR / FORMAT_MARKER
        kind = self._format.kind
        if marker.exists():
            try:
                found = json.loads(marker.read_text()).get("format")
            except (OSError, ValueError, AttributeError) as exc:
                raise StateError(f"the format marker of session {path.name!r} cannot be read") from exc
        else:
            found = _NATIVE_FORMAT.kind
        claimable = found == _NATIVE_FORMAT.kind and kind != found and not marker.exists()
        if claimable and (is_new or self._is_empty(path)):
            marker.parent.mkdir(exist_ok=True)
            write_json_atomic(marker, {"format": kind})
            fsync_dir(marker.parent)
            return not is_new
        if found != kind:
            raise StateError(f"session {path.name!r} is in the {found!r} format; this service writes {kind!r}")
        return False

    @staticmethod
    def _is_empty(path: Path) -> bool:
        """True when the session holds nothing but the lock file this open just took.

        The lock lives in the record directory (``MANIFEST_DIR``). A session that recorded anything has more:
        a take directory beside the record directory, or a manifest, calibration record or marker inside it.
        """
        if {entry.name for entry in path.iterdir()} - {MANIFEST_DIR}:
            return False
        record = path / MANIFEST_DIR
        return not record.is_dir() or {entry.name for entry in record.iterdir()} <= {SESSION_LOCK_FILE}

    def _require_quarantine_location(self, session_id: str | None) -> None:
        """Refuse to record where a take marked bad could not be set aside, in a sentence that names no path."""
        if not self._config.quarantine:
            return
        problem = quarantine_location_problem(Path(self._config.output_root), session_id)
        if problem is not None:
            raise ConfigurationError(
                f"quarantine location {problem}: it must be a plain directory on the same file system as the "
                "recordings"
            )

    def _prepare_session_assets(self, session_path: Path, is_new: bool) -> None:
        """Preserve caller-supplied assets in a new session; verify the session's own copies on reopen.

        A new session copies each supplied asset in and records its hash. A reopened session never consults
        the original input paths: it requires the preserved copy to exist and match the recorded hash.
        """
        assets = self._config.calibration_assets
        record_path = session_path / MANIFEST_DIR / CALIBRATION_RECORD
        if is_new:
            record: dict[str, str | None] = {}
            for asset in assets:
                source = Path(asset.path)
                if source.is_file():
                    shutil.copy2(source, session_path / asset.name)
                    record[asset.name] = _sha256(session_path / asset.name)
                elif asset.required:  # it vanished after the up-front check: never downgrade it to optional
                    raise ConfigurationError(
                        f"required calibration asset {asset.name!r} is not available at {source}"
                    )
                else:
                    record[asset.name] = None
                    self._issues.append(f"optional calibration asset {asset.name!r} not found at {source}")
            write_json_atomic(record_path, record)
            write_yaml_atomic(session_path / SESSION_CONFIG_FILE, self._session_config())
            return
        self._check_frozen_frame_types(session_path)
        record = json.loads(record_path.read_text()) if record_path.is_file() else {}
        for asset in assets:
            recorded, preserved = record.get(asset.name), session_path / asset.name
            if recorded is not None and preserved.is_file() and _sha256(preserved) == recorded:
                continue
            problem = f"calibration asset {asset.name!r}: session copy is missing, changed or was never preserved"
            if asset.required:
                raise FrozenSessionError(problem)
            self._issues.append("optional " + problem)

    def _check_frozen_frame_types(self, session_path: Path) -> None:
        """Refuse to reopen a session whose frozen numeric frame types differ from the active declarations.

        Alignment reads the session's config.yaml, so a source declared differently now would resample a later
        take by rules other than the ones its session froze. A session with no config.yaml is left to recovery
        and discard; ``_start_impl`` refuses to record into it.
        """
        path = session_path / SESSION_CONFIG_FILE
        if not path.is_file():
            return
        try:
            frozen = yaml.safe_load(path.read_text())
            default = (frozen.get("recording") or {}).get("numeric_frame_type", _DEFAULT_NUMERIC_FRAME_TYPE)
            entries = frozen["numeric_sources"]
            names = [e["name"] for e in entries]
            if len(set(names)) != len(names):
                raise ValueError("a source is declared twice")
            declared = {e["name"]: e.get("frame_type", default) for e in entries}
        except (OSError, yaml.YAMLError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise FrozenSessionError(f"{path} has no readable source declarations: {exc}") from exc
        for spec in self._config.numeric_sources:
            if spec.name not in declared:
                raise FrozenSessionError(f"source {spec.name!r} is not declared in {path}; open a new session")
            requested = _DEFAULT_NUMERIC_FRAME_TYPE if spec.frame_type is None else spec.frame_type
            if declared[spec.name] != requested:
                raise FrozenSessionError(
                    f"source {spec.name!r} was frozen with frame type {declared[spec.name]!r} but is now "
                    f"{requested!r}; open a new session to record with the new frame type"
                )

    def _session_config(self) -> dict[str, Any]:
        """The session's ``config.yaml``: the station identity and the source declarations time alignment reads.

        Each source is declared by name with the frame type that says how its fields are resampled. A latency is
        written only for a source the configuration gives one, since a latency that was never measured must not
        be recorded as zero. It also states the software that opened the session (``produced_by``).
        """
        config = self._config
        data: dict[str, Any] = {}
        # Which software recorded the session; written once here, so a reopening build never restates it.
        stamp_produced_by(data)
        # The station identity analytics tools map a recorded session back to its station with.
        if config.station_label:
            data["meta"] = {"egocap_station_name": config.station_label}
        # The default frame types for sources that declare none.
        data["recording"] = {
            "video_frame_type": "RGBCameraFrame",
            "numeric_frame_type": _DEFAULT_NUMERIC_FRAME_TYPE,
        }
        latency = config.latency or {}

        def declare(name: str, frame_type: str | None = None) -> dict[str, Any]:
            """One source's declaration; a frame type or latency appears only when it is known."""
            entry: dict[str, Any] = {"name": name}
            if frame_type is not None:
                entry["frame_type"] = frame_type
            if name in latency:
                entry["latency"] = latency[name]
            return entry

        data["video_sources"] = [declare(s.name) for s in config.video_sources]
        data["numeric_sources"] = [declare(s.name, s.frame_type) for s in config.numeric_sources]
        return data

    def _seed_group_assets(self, session_path: Path, group: str) -> None:
        """Copy the session's frozen config.yaml and preserved calibration assets into a routed group.

        Idempotent: a later take routed into the same group re-checks every file but copies nothing new.
        All or nothing: a call that fails takes away the files it had placed.
        A group's existing config.yaml must come from the same station as this session, or this
        assignment is refused outright rather than finalizing under conflicting station metadata.
        Compares only the station key, not the whole structure: a correction
        (``update_episode_task_description.py``) legitimately rewrites a group's config.yaml meta
        after the fact (task description, studio), and that difference alone must not refuse this
        copy. It says nothing of whether a later take may be filed into such a group: ``assign_output``
        refuses a group whose studio or task no longer says what the take was recorded under, and a
        correction that changes either drops the group from the session's routes
        (``route.forget_group``), so a later take claims a fresh group instead.
        """
        group_dir = session_path.parent / group
        session_config = session_path / SESSION_CONFIG_FILE
        if session_config.is_file():
            session_data = yaml.safe_load(session_config.read_text()) or {}
            group_config = group_dir / SESSION_CONFIG_FILE
            if group_config.is_file():
                group_data = yaml.safe_load(group_config.read_text()) or {}
                session_station = session_data.get("meta", {}).get("egocap_station_name")
                group_station = group_data.get("meta", {}).get("egocap_station_name")
                if group_station != session_station:
                    raise ConfigurationError(
                        f"group {group!r}: existing config.yaml station name does not match this session's"
                    )
            else:
                write_yaml_atomic(group_config, session_data)
        record_path = session_path / MANIFEST_DIR / CALIBRATION_RECORD
        record: dict[str, str | None] = json.loads(record_path.read_text()) if record_path.is_file() else {}
        placed: list[Path] = []
        try:
            for asset in self._config.calibration_assets:
                recorded_hash = record.get(asset.name)
                if recorded_hash is None:
                    # Recorded absent (or optional and not yet seen): never required at the group either.
                    continue
                session_copy = session_path / asset.name
                if not session_copy.is_file() or _sha256(session_copy) != recorded_hash:
                    raise ConfigurationError(
                        f"session calibration asset {asset.name!r} was preserved but is now missing or changed"
                    )
                group_copy = group_dir / asset.name
                if group_copy.is_file():
                    if _sha256(group_copy) != recorded_hash:
                        raise ConfigurationError(
                            f"group {group!r}: existing {asset.name!r} does not match this session's"
                        )
                    continue
                _copy_file_atomic(session_copy, group_copy)
                placed.append(group_copy)
        except BaseException:
            # A group is given every file its session kept or none of this call's: files that belong together,
            # as the two of a glove calibration do, are never left there by halves. The take is retained, and
            # finishing it seeds the group again; a take that is discarded instead leaves no half behind.
            for seeded in placed:
                with contextlib.suppress(OSError):
                    seeded.unlink()
            raise

    def _required_sources(self, manifest: EpisodeManifest) -> tuple[str, ...]:
        """The sources this take must hold rows of: every required one, less those an exempt take is let off."""
        required = self._config.qc.required_sources
        if not manifest.capture_checks_exempt:
            return required
        return tuple(s for s in required if s not in self._config.qc.not_required_when_exempt)

    def _same_configuration(self, manifest: EpisodeManifest) -> bool:
        """Whether this service may finish the take: its data is laid out as this configuration lays it out, or
        as it lays it out with one of a source's ``earlier_layouts`` in place.

        Only the layout-affecting parts must match, so a new capture policy, a changed quarantine switch or a
        newer checking algorithm cannot strand a take that is completely written. A CHECKED take already carries
        its decision and the policy that made it. A SEALED take is still to be judged, and it is judged by the
        policy in force now, exactly as it would have been had nothing stopped the recorder; its record then names
        that policy (see ``_judged_under``).
        """
        return any(_laid_out_as(manifest, config, layout) for config, layout in self._layouts)

    def _laid_out_by(self, manifest: EpisodeManifest) -> ServiceConfig:
        """The configuration the take's data is laid out by: this one, or this one with the earlier
        declaration of a source that the take's record matches. A take that matches none is held to this one."""
        matching = (config for config, layout in self._layouts if _laid_out_as(manifest, config, layout))
        return next(matching, self._config)

    def _settings_changed(self, manifest: EpisodeManifest) -> bool:
        """Whether a take still to be judged was recorded under other checking rules than the ones in force."""
        # A take of an earlier layout is held to that layout under today's rules, never to today's layout.
        config = self._laid_out_by(manifest)
        return manifest.storage_phase == "SEALED" and manifest.config_digest != _digest(config)

    def _judged_under(self, manifest: EpisodeManifest) -> dict[str, Any]:
        """What a take's record says about the rules that judge it, for the checkpoint that holds the verdict.

        The record names the configuration and the capture policy the verdict was made under. For a take judged
        when it stopped these are the ones it was created with and nothing changes. For one finished after the
        settings or the software changed they are today's, and a note says so, so that nobody reads the verdict
        against the policy that was in force while the take was recorded.
        """
        if not self._settings_changed(manifest):
            return {}
        capture = self._config.qc.capture
        # The digests stay those of the layout the take was written by: its data is not rewritten.
        config = self._laid_out_by(manifest)
        return {
            "config_digest": _digest(config),
            "layout_digest": _layout_digest(config),
            "capture_policy": policy_to_dict(capture) if capture else None,
            "issues": [*manifest.issues, JUDGED_LATER_NOTE],
        }

    def _add_pending(self, manifest: EpisodeManifest, issues: tuple[str, ...] = ()) -> None:
        """Record an unresolved episode of the open session and whether a safe recovery step exists for it."""
        self._pending[manifest.episode_id] = self._pending_record(
            manifest, self._root(manifest.pending_path), issues
        )

    def _pending_record(
        self,
        manifest: EpisodeManifest,
        pending_path: Path,
        issues: tuple[str, ...] = (),
        *,
        found_in: Path | None = None,
    ) -> PendingEpisode:
        """An episode that waits for someone, as this configuration sees it: what it is, why it waits and
        whether it can be recovered.

        ``found_in`` is given for a record found in a session directory it was not written for. Such a record
        is named after the directory it is in, so that it cannot be mistaken for the take it is a copy of, and
        it is never recoverable.
        """
        same_config = self._same_configuration(manifest)
        phase, problems = manifest.storage_phase, list(issues)
        # One note for why it waits, the most decisive first.
        if found_in is not None:
            problems.append(MISPLACED_RECORD)
        elif manifest.discard_requested:
            problems.append("a discard of this take was started and did not finish")
        elif phase == "REJECTED":
            problems.append("rejected by the integrity check; its data was kept")
        elif phase == "WRITING":
            problems.append("interrupted while writing; completeness cannot be established")
        elif not same_config:
            problems.append("recorded with a different configuration")
        recoverable = phase in ("SEALED", "CHECKED") and same_config
        session_id = manifest.session_id if found_in is None else found_in.name
        return PendingEpisode(
            session_id,
            manifest.episode_id if found_in is None else f"{session_id}/{manifest.final_path}",
            manifest.episode_index,
            pending_path,
            phase,
            recoverable and not manifest.discard_requested and found_in is None,
            tuple(problems),
            manifest.task,
            manifest.operator,
            manifest.duration_seconds,
            tuple(manifest.issues),
            manifest.finalization,
            manifest.discard_requested,
            found_in is not None,
            manifest.session_id if found_in is not None else "",
            same_config and self._settings_changed(manifest),
        )

    def _root(self, relative: str) -> Path:
        """Absolute path of a session-relative manifest path (the session directory for an empty one)."""
        assert self._session is not None
        return self._session.session_path / relative

    def _source_declarations(self) -> list[dict[str, Any]]:
        """Ordered source declarations recorded in each manifest."""
        cfg = self._config
        return [{"kind": "numeric", **asdict(s)} for s in cfg.numeric_sources] + [
            {"kind": "video", **asdict(s)} for s in cfg.video_sources
        ]

    async def _start_impl(
        self,
        task: str,
        operator: str,
        task_details: str,
        exempt: bool = False,
        practice: bool = False,
    ) -> EpisodeInfo:
        """Checkpoint a WRITING manifest, then open the real store; enter RECORDING only on success."""
        if self._session is None or self._closing:
            raise StateError("no open session")
        if self._phase is not RecordingPhase.IDLE:
            raise StateError(f"cannot start an episode while {self._phase.value}")
        if self._pending:
            raise StateError(f"unresolved pending episodes: {sorted(self._pending)}")
        if self._blocking:
            raise StateError(f"unreadable episode manifests must be resolved first: {self._blocking}")
        session = self._session
        if not (session.session_path / SESSION_CONFIG_FILE).is_file():
            raise StateError("session has no frozen source declarations; start a new session to record")
        # Asked again for every take: the folder can be replaced while the session is open.
        self._require_quarantine_location(session.session_id)
        index = next_episode_index(session.session_path)
        pending_name, final_name = episode_dir_names(index)
        manifest = EpisodeManifest(
            session_id=session.session_id,
            episode_id=f"{session.session_id}/episode_{index}",
            episode_index=index,
            config_digest=_digest(self._config),
            layout_digest=_layout_digest(self._config),
            task=task,
            task_details=task_details,
            operator=operator,
            sources=self._source_declarations(),
            pending_path=pending_name,
            final_path=final_name,
            # The policy the take is recorded under. It is the one that judges the take unless the settings
            # change before an interrupted take is finished; the record is then given the policy that did.
            capture_policy=policy_to_dict(self._config.qc.capture) if self._config.qc.capture else None,
            # The studio is decided now, so a later change of task cannot reroute a take waiting for QC.
            studio=resolve_studio(task, self._config.routing) if self._config.routing is not None else None,
            capture_checks_exempt=exempt,
            practice=practice,
        )
        try:
            missing = self._format.unavailable(manifest)
        except FormatInputsError as exc:
            # A format's own refusal (a calibration file it will not build on) is worded for the operator.
            raise StateError(f"the {self._format.kind} format cannot record: {exc}") from exc
        if missing:
            # Refused before anything is written, so the service stays idle and nothing is left to discard.
            raise StateError(f"the {self._format.kind} format cannot record: missing {', '.join(missing)}")
        take = _Take(manifest, list(self._source_kinds), None)
        take.beat_stalls = self._lock.stalls if self._lock is not None else 0
        self._phase = RecordingPhase.STARTING
        self._take = take
        self._start_task = asyncio.current_task()
        try:
            await self._call(take, write_manifest, session.session_path, manifest)
            take.released = False
            take.recorder = await self._call(
                take,
                self._format.open_recorder,
                TakeContext(
                    session.session_path / pending_name,
                    manifest,
                    self._config.numeric_sources,
                    self._config.video_sources,
                ),
            )
            # Optional: only a recorder that read calibration for the take has any.
            take.calibration = getattr(take.recorder, "calibration", None)
            await self._call(take, take.recorder.start)
        except Exception as exc:
            logger.warning("episode start failed: %s", exc)
            # Nothing of a take that failed to start is kept, so encoders it started are stopped, not finished.
            await self._abandon_encoders(take)
            if manifest_path(session.session_path, index).exists():
                # The take waits to be discarded, and its result says so: without one, whoever shows the last
                # result would go on showing the take before this one.
                self._last_result = await self._retain(take, f"start failed{self._because(exc)}: {exc}")
            else:
                self._take = None
                self._phase = RecordingPhase.IDLE
            raise
        self._phase = RecordingPhase.RECORDING
        take.worker = self._own(self._worker(take), f"worker-{index}")
        return EpisodeInfo(session.session_id, manifest.episode_id, index, session.session_path / pending_name)

    # -- worker -------------------------------------------------------------------

    async def _worker(self, take: _Take) -> None:
        """Write accepted samples in admission order until admission closes and the queue is empty."""
        while True:
            if take.queue:
                sample = take.queue.popleft()
                try:
                    await self._call(take, self._write, take, sample)
                except Exception as exc:  # noqa: BLE001 - a write failure retains the take; stop reports it
                    logger.error("episode write failed: %s", exc)
                    take.error = f"write failed{self._because(exc)}: {exc}"
                    take.admission_closed = True
                    return
                continue
            if take.admission_closed:
                return
            take.wake.clear()
            await take.wake.wait()

    @staticmethod
    def _write(take: _Take, sample: NumericSample | VideoSample) -> None:
        """Hand one owned sample to the recorder (runs on the storage thread), then record its progress."""
        assert take.recorder is not None
        take.recorder.append(sample)
        take.written[sample.source] += 1
        span = take.span.setdefault(sample.source, [sample.capture_time, sample.capture_time])
        span[1] = sample.capture_time

    # -- stop, finish, discard ----------------------------------------------------

    async def _stop_impl(self, take: _Take, wait_for_verdict: bool = True) -> EpisodeResult:
        """Close admission at one event-loop step, drain the queue, then run the sealed-episode chain.

        Or, when the caller does not wait for the verdict, seal the take and hand the rest of the chain over.
        """
        self._phase = RecordingPhase.STOPPING
        take.admission_closed = True
        take.wake.set()
        if take.worker is not None:
            with take.clock.stage("writing out what was accepted"):
                await asyncio.wait({take.worker})
        if take.error:
            return await self._retain(take, take.error)
        if wait_for_verdict:
            return await self._finish_impl(take)
        # Whatever the beat did while the take was recorded is noted before the first checkpoint.
        self._note_beat(take)
        try:
            unsealed = await self._seal(take)
        except Exception as exc:  # noqa: BLE001 - a failed seal retains the take with its diagnostic
            logger.error("sealing episode %s failed: %s", take.episode_id, exc)
            return await self._retain(take, f"writing step failed{self._because(exc)}: {exc}")
        return unsealed or self._hand_over(take)

    def _hand_over(self, take: _Take) -> EpisodeResult:
        """Give a sealed take to the checker and free the session for the next take.

        The take's data is safe from here on: it is complete on disk under a record that says SEALED, which is
        what a restart finishes from. Nothing that follows needs the take to be the session's current one.
        """
        self._checking[take.episode_id] = take
        take.verdict = self._verdicts[take.episode_id] = asyncio.get_running_loop().create_future()
        self._take = None
        self._phase = RecordingPhase.IDLE
        self._hold_for_waiting_take()
        if self._checker is None or self._checker.done():
            self._checker = self._own(self._check_in_turn(), "checker")
        return self._result(take, Disposition.CHECKING, tuple(take.manifest.issues))

    async def _check_in_turn(self) -> None:
        """Check and finalize the takes handed over, one at a time in the order they were stopped.

        One at a time and in order, so that kept takes are filed in the order they were recorded and no two
        takes are ever given a place at once.
        """
        while self._checking:
            take = next(iter(self._checking.values()))
            # The stop that handed the take over still owns it until its own operation has ended.
            await take.idle.wait()
            take.operation = "check"
            take.clock = StageClock()
            take.operating = True
            take.idle.clear()
            waited = self._kept_waiting()
            try:
                verdict = await self._outcome(self._finish_impl(take))
            except BaseException:
                # The checker itself is ending. Whoever waits for a verdict is answered, never left waiting.
                self._checks_stopped()
                raise
            finally:
                # A check that waited for a take is not slow: only its own work is held against the limit.
                aside = self._kept_waiting() - waited
                slow = _SLOW_OPERATION_SECONDS + aside
                take.clock.log(logger, slow, f"episode {take.episode_id}: the checks after its stop was answered")
                if aside > 0.0:
                    logger.info(
                        "episode %s: for %.0f ms of that it stood aside for a take", take.episode_id, aside * 1e3
                    )
                take.operating = False
                take.operation = ""
                self._refresh_idle(take)
                self._checking.pop(take.episode_id, None)
            result, error = verdict
            if error is not None:
                verdict = result, error = self._left_unjudged(take, error)
            if error is None:
                self._last_result = result
                take.left_waiting = result.disposition is Disposition.RECOVERY_REQUIRED
                self._hold_for_waiting_take()
            assert take.verdict is not None
            take.verdict.set_result(verdict)

    def _left_unjudged(self, take: _Take, error: Exception) -> tuple[Any, Exception | None]:
        """The verdict of a take whose checks raised past their own handling: it waits, to be recovered.

        Its data is as it was sealed, so it is listed like a take a restart found unjudged, and a recovery
        runs the checks again. A take that is past judging, or that cannot be listed, keeps the failure.
        """
        m = take.manifest
        logger.error("the checks of episode %s ended without a verdict: %s", m.episode_id, error, exc_info=error)
        if m.storage_phase not in UNRESOLVED_PHASES:
            return None, error
        message = f"its checks could not be finished: {error}"
        try:
            take.error = message
            self._add_pending(m, (message,))
            self._retained[m.episode_id] = take
            return self._result(take, Disposition.RECOVERY_REQUIRED, (message,)), None
        except Exception:  # noqa: BLE001 - the first failure is the one reported
            logger.exception("episode %s could not be listed as waiting", m.episode_id)
            return None, error

    def _checks_stopped(self) -> None:
        """Answer every verdict still waited for with a failure: the checker ends without having given it."""
        stopped = RuntimeError("the checks were stopped before they had ended")
        for take in self._checking.values():
            if take.verdict is not None and not take.verdict.done():
                take.verdict.set_result((None, stopped))
        self._checking.clear()

    def _hold_for_waiting_take(self) -> None:
        """With no current take, make a take the checker left waiting the current one.

        That is the state a stop that waited leaves such a take in: it holds the next start until it is
        recovered or discarded, and the session says so (RECOVERY_REQUIRED). While another take is current the
        waiting one cannot take its place, so this is asked again whenever the session falls idle.
        """
        if self._take is not None:
            return
        waiting = (t for episode_id, t in self._retained.items() if t.left_waiting and episode_id in self._pending)
        take = next(waiting, None)
        if take is not None:
            self._take = take
            self._phase = RecordingPhase.RECOVERY_REQUIRED

    async def _earlier_checks(self) -> None:
        """Wait until every take handed over to the checker has its verdict."""
        while self._checker is not None and not self._checker.done():
            await asyncio.wait({self._checker})

    async def _seal(self, take: _Take) -> EpisodeResult | None:
        """Finish the take's files and save its SEALED record; the result of a take that is retained instead."""
        assert take.recorder is not None
        with take.clock.stage("seal"):
            counts = await self._call(take, take.recorder.seal)
        take.released = True
        mismatch = [
            f"{s}: accepted {take.accepted[s]}, sealed {counts.get(s)}"
            for s in take.accepted
            if counts.get(s) != take.accepted[s] or take.written[s] != take.accepted[s]
        ]
        if mismatch:
            return await self._retain(take, "count mismatch: " + "; ".join(mismatch))
        try:
            await self._checkpoint(
                take,
                counts={s: {"accepted": take.accepted[s], "written": take.written[s]} for s in take.accepted},
                continuity=take.continuity_record(),
                synthetic_capture=(
                    None
                    if take.mock_sources is None
                    else any(take.written.get(s, 0) > 0 for s in take.mock_sources)
                ),
                synthetic_sources=(
                    None
                    if take.mock_sources is None
                    else sorted(s for s in take.mock_sources if take.written.get(s, 0) > 0)
                ),
                duration_seconds=take.duration(),
                evidence=take.evidence_record(),
                storage_phase="SEALED",
            )
        except Exception as exc:  # noqa: BLE001 - reported as a clear, final failure of this take
            # Not recoverable by design: the files are sealed but the take is still WRITING on disk.
            return await self._retain(
                take,
                f"the take was written and sealed{self._because(exc)}, but its SEALED manifest could "
                f"not be saved ({exc}); it cannot be resumed, so discard it with discard_pending and "
                "record again",
            )
        return None

    async def _finish_impl(self, take: _Take) -> EpisodeResult:
        """Seal, check and finalize (or reject) the take, resuming from whichever phase its manifest records."""
        m = take.manifest
        session_path = self._root("")
        # A take checked after its stop was answered lets a later take have the processor.
        handed_over = take.episode_id in self._checking
        # Whatever the beat did while the take was recorded is noted before the first checkpoint below.
        self._note_beat(take)
        try:
            if m.storage_phase == "WRITING":
                unsealed = await self._seal(take)
                if unsealed is not None:
                    return unsealed
            if self._take is take:
                self._phase = RecordingPhase.FINALIZING
                # Takes are filed in the order they were recorded: those stopped before this one go first.
                await self._earlier_checks()
            # Establish where the episode really is (and that it is ours) before any check, write or rename.
            try:
                where = await self._call(take, self._format.locate, session_path, m)
            except FileNotFoundError:
                # Only a take whose removal was already decided can have no data left: just its record remains.
                if not (m.storage_phase == "CHECKED" and m.finalization == FINALIZATION_REMOVE):
                    raise
                where = "removed"
            if m.storage_phase == "SEALED":
                if where != "pending":
                    raise FileNotFoundError("a sealed episode must still be in its pending directory")
                with take.clock.stage("integrity check"):
                    report = await self._call(
                        take,
                        self._format.check_integrity,
                        session_path / m.pending_path,
                        # The arrays the take was written with: one of an earlier layout lacks a later field.
                        self._laid_out_by(m).numeric_sources,
                        self._config.video_sources,
                        self._required_sources(m),
                        {s: c["accepted"] for s, c in m.counts.items()},
                        self._stand_aside if handed_over else None,
                        dict(self._config.qc.posed_rows),
                    )
                if report.outcome is Outcome.ERROR:
                    return await self._retain(take, "quality check errored: " + "; ".join(report.issues))
                capture = None
                judged = self._config.qc.capture is not None and not m.capture_checks_exempt
                if report.outcome is Outcome.PASSED and judged:
                    # Capture quality is judged only on integrity-valid data; the checker reports its own errors.
                    # A take started as exempt is not judged at all, so it records SKIPPED like one with no policy.
                    with take.clock.stage("capture checks"):
                        if handed_over:
                            # Not begun beside a take; once begun they are short and run to their end.
                            await self._call(take, self._stand_aside)
                        capture = await self._call(
                            take,
                            self._format.check_capture,
                            session_path / m.pending_path,
                            self._config.qc.capture,
                        )
                        capture = with_synthetic_gate(capture, m.synthetic_capture)
                elif (
                    report.outcome is Outcome.PASSED
                    and m.synthetic_capture is True
                    and not m.capture_checks_exempt
                ):
                    # No capture policy, but a take from a generated source still fails its one check.
                    capture = with_synthetic_gate(QualityReport(Outcome.PASSED, (), (), ()), True)
                decision = decide(capture)
                if decision is QcDecision.ERROR:
                    # Unlike a measured failure, an unmeasured gate says nothing about the take: keep it SEALED and
                    # retained so a recovery re-runs the checks (or the operator discards it), never as unflagged
                    # data.
                    assert capture is not None
                    return await self._retain(take, "capture quality check errored: " + "; ".join(capture.issues))
                await self._checkpoint(
                    take,
                    **self._judged_under(m),
                    quality=report_to_dict(report),
                    capture_quality=report_to_dict(capture) if capture else None,
                    qc_decision=decision.value,
                    finalization=finalization_for(report.outcome, decision, self._config.quarantine),
                    storage_phase="CHECKED",
                )
            if m.storage_phase == "CHECKED":
                # Here, where every judged take passes, a resumed one included: the log drops a repeated line.
                refusal = _refusal(m)
                if refusal is not None:
                    await self._log_refusal(take, "data_check", *refusal)
                # And whatever it did while the take was checked, before the checkpoint that finishes the take.
                self._note_beat(take)
                if m.finalization == FINALIZATION_KEEP:
                    if m.studio is not None and m.assignment is None:
                        await self._assign_output(take)
                    # After a crash between the rename and the FINALIZED checkpoint the pending directory is
                    # gone and the final one already holds the data: never rewrite it, only verify its identity.
                    if where == "pending":
                        await self._call(
                            take,
                            self._format.write_attributes,
                            session_path / m.pending_path,
                            self._attributes(m, take.timing, take.capture_session),
                        )
                    final = await self._call(take, self._format.finalize, session_path, m)
                    # Before the checkpoint, so that a recovery after an interruption repeats them.
                    if m.assignment is not None:
                        await self._refresh_totals(take, final.parent)
                    await self._checkpoint(take, storage_phase="FINALIZED")
                elif m.finalization == FINALIZATION_QUARANTINE:
                    # The same steps as a kept take, published in the session's quarantine folder instead. After a
                    # crash between the rename and the QUARANTINED checkpoint the take is already there, so the
                    # folder is not prepared again and the data is not rewritten: only its identity is verified.
                    if where == "pending":
                        await self._call(take, self._prepare_quarantine, session_path, m.session_id)
                        await self._call(
                            take,
                            self._format.write_attributes,
                            session_path / m.pending_path,
                            self._attributes(m, take.timing, take.capture_session),
                        )
                    final = await self._call(take, self._format.finalize, session_path, m)
                    # The folder's totals are what lists this take as not valid. They are rewritten before the
                    # checkpoint: interrupted in between, the take is still pending and a recovery repeats them.
                    await self._refresh_totals(take, final.parent)
                    await self._checkpoint(take, storage_phase="QUARANTINED")
                elif m.finalization == FINALIZATION_REMOVE:
                    # Remove only this take's owned data; a failed removal retains the take (visible, recoverable).
                    if where == "pending":
                        await self._call(take, self._format.remove, session_path, m)
                    await self._checkpoint(take, storage_phase="REJECTED")
                elif m.finalization == FINALIZATION_RETAIN:
                    await self._checkpoint(take, storage_phase="REJECTED")  # the data stays for resolution
                else:
                    raise ValueError(f"unknown finalization {m.finalization!r}")
        except Exception as exc:  # noqa: BLE001 - any storage failure retains the take with its diagnostic
            logger.error("finishing episode %s failed: %s", m.episode_id, exc)
            return await self._retain(take, f"{m.storage_phase.lower()} step failed{self._because(exc)}: {exc}")
        return self._conclude(take)

    async def _log_refusal(self, take: _Take, kind: str, verdict: str, reasons: list[str]) -> None:
        """Append the refused take's line to its session's failure log, on the take's storage thread.

        The verdict stands whatever happens here: a line that cannot be written is a warning.
        """
        m = take.manifest
        # A reason that quotes a failure names files by their place on this computer.
        reasons = [_from_output_root(reason, self._config.output_root) for reason in reasons]
        try:
            await self._call(
                take, log_episode_errors, self._root(""), m.episode_index, kind, reasons, verdict, m.episode_id
            )
        except Exception as exc:  # noqa: BLE001 - the log is a convenience, the manifest is the record
            logger.warning("the failure log line of episode %s was not written: %s", take.episode_id, exc)

    async def _refresh_totals(self, take: _Take, group_dir: Path) -> None:
        """Recompute the totals of the group or quarantine folder a take was just renamed into; best effort.

        The take is already in place and the totals are derived from the episodes themselves, so a failure here
        (an unreadable sibling, a damaged stamp) must not strand it: the failure is noted on the take and the
        next take published there recomputes them.
        """
        try:
            await self._call(take, refresh_group_totals, group_dir)
        except Exception as exc:  # noqa: BLE001 - reported on the result, never fatal
            logger.error("refreshing totals of %s failed: %s", group_dir, exc)
            take.manifest.issues.append(f"group totals were not refreshed: {exc}")

    def _prepare_quarantine(self, session_path: Path, session_id: str) -> None:
        """Claim the session's quarantine folder and give it the session's frozen config and calibration files.

        Runs on the take's storage thread, before the take is renamed into the folder. Repeating it changes
        nothing, so a recovery after a failure part-way simply runs it again.
        """
        claim_quarantine_group(session_path, session_id)
        self._seed_group_assets(session_path, quarantine_group(session_id))

    async def _assign_output(self, take: _Take) -> None:
        """Freeze the kept take's group and slot durably, before anything is published to them."""
        m = take.manifest
        session_path = self._root("")

        def assign() -> tuple[str, int]:
            """Claim the group and slot on the take's worker thread, skipping slots other manifests hold."""
            manifests, _ = scan_manifests(session_path)
            # A discarded take never published its slot, so it no longer holds one; unresolved takes still do.
            reserved = [
                (x.assignment["group"], x.assignment["slot"])
                for x in manifests
                if x.assignment is not None and x.storage_phase != "DISCARDED"
            ]
            group, slot = assign_output(
                session_path, m.session_id, m.studio, m.task, m.operator, reserved, datetime.datetime.now()
            )
            self._seed_group_assets(session_path, group)
            return group, slot

        group, slot = await self._call(take, assign)
        await self._checkpoint(take, assignment={"group": group, "slot": slot})

    async def _checkpoint(self, take: _Take, **changes: Any) -> None:
        """Make ``changes`` durable in the manifest, and publish them in memory only after the write succeeded.

        The intended record is a detached copy; if the write fails the in-memory manifest keeps the last durable
        phase, so a retry in this process and a restart see the same state.
        """
        snapshot = replace(take.manifest, **changes)
        await self._call(take, write_manifest, self._root(""), snapshot)
        for name, value in changes.items():
            setattr(take.manifest, name, value)

    def _attributes(
        self,
        m: EpisodeManifest,
        timing: dict[str, Any] | None = None,
        capture_session: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dataset-level metadata written to a kept episode, using the names existing readers consume.

        Only checks that actually ran are reported: the mandatory integrity check is recorded, and capture
        QC is either its real per-check results and decision or explicitly SKIPPED, never implied to have
        passed. ``bad_episode`` marks kept data the capture checks flagged, so a consumer never has to infer it.
        """
        quality = m.quality or {}
        decision = QcDecision(m.qc_decision) if m.qc_decision else QcDecision.SKIPPED  # older records ran none
        report = report_from_dict(m.capture_quality) if m.capture_quality else None
        rows = [
            c["written"]
            for s, c in m.counts.items()
            if any(d["name"] == s and d["kind"] == "video" for d in m.sources)
        ]
        rows = rows or [c["written"] for c in m.counts.values()]
        attributes = {
            "task_description": m.task,
            "instruction_language": m.task,
            # Free-text context kept apart from task_description, which readers key on.
            "task_details": m.task_details,
            "operator_name": m.operator,
            "episode_length": max(rows, default=0),
            "episode_duration": m.duration_seconds,
            # The time the episode is finalized, not the time recording started. A take
            # recovered after a crash is not resumed, so it carries its recovery date.
            "recorded_at": time.strftime("%Y-%m-%d; %H-%M-%S"),
            "integrity_check_passed": quality.get("outcome") == "PASSED",
            "integrity_check_issues": list(quality.get("issues", [])),
            **quality_attributes(decision, report, m.capture_policy),
            # Stated on every episode, so a reader never has to infer it from where the episode was found.
            "quarantined": m.finalization == FINALIZATION_QUARANTINE,
            # Why an episode recorded under a capture policy still says SKIPPED: it was started as exempt.
            "capture_qc_exempt": m.capture_checks_exempt,
            # Whether the capture was synthetic (a mock or a replay), stated only when it was known.
            **({"synthetic_capture": m.synthetic_capture} if m.synthetic_capture is not None else {}),
            **({"synthetic_sources": m.synthetic_sources} if m.synthetic_sources is not None else {}),
            # That the take is a practice take, stated only on one that is: no other episode gets the word.
            **({"practice": True} if m.practice else {}),
            "config_digest": m.config_digest,
            "sources": m.sources,
        }
        if timing:
            attributes["timing"] = timing
        if capture_session:
            attributes["capture_session"] = capture_session
        if m.assignment is not None:
            attributes.update(
                {"studio": m.studio, "route_group": m.assignment["group"], "output_index": m.assignment["slot"]}
            )
        if self._config.latency:
            attributes["latency"] = dict(self._config.latency)
        if self._config.calibration_assets:
            session_path = self._root("")
            attributes["calibration_assets"] = {
                a.name: _sha256(session_path / a.name)
                for a in self._config.calibration_assets
                if (session_path / a.name).is_file()
            }
        return attributes

    async def _discard_impl(self, take: _Take) -> EpisodeResult:
        """Settle the worker and encoders, then remove only this episode's unfinished data."""
        take.admission_closed = True
        take.wake.set()
        if take.worker is not None:
            await asyncio.wait({take.worker})
        m = take.manifest
        session_path = self._root("")
        try:
            # The take's data is going by the operator's decision, so its encoders are stopped, not finished:
            # one that ended badly, or whose release failed when the take was to be kept, holds nothing now.
            if not await self._abandon_encoders(take):
                return await self._retain(take, ENCODER_STILL_RUNNING)
            # Asked first, changing nothing: a discard that is going to be refused (the take is already
            # published) must not leave a record saying one began, which would then refuse its recovery.
            try:
                await self._call(take, self._format.discardable_pending, session_path, m)
            except AlreadyPublished as exc:
                # Nothing was tried and nothing can be: the take is saved and only its last record is missing.
                logger.warning("discard of episode %s was refused: %s", m.episode_id, exc)
                return await self._retain(
                    take, "discard refused: the take is already in its final place; recover it to finish"
                )
            except PermissionError as exc:
                logger.error("discard of episode %s was refused: %s", m.episode_id, exc)
                return await self._retain(
                    take, "discard refused: the directory under the take's name is not the take's own"
                )
            # The intent is durable before anything is deleted: whatever interrupts the removal, the record says
            # that this take's data was being removed, so its emptied directory is still its own and the discard
            # can be repeated.
            if not m.discard_requested:
                await self._checkpoint(take, discard_requested=True)
            await self._call(take, self._format.remove, session_path, m)
            if m.finalization == FINALIZATION_QUARANTINE:
                # A claim of the quarantine folder that was interrupted for this take is never repeated now.
                # Nothing else can be claiming: a take waiting with this intent keeps the session from recording.
                await self._call(take, discard_quarantine_claim, session_path)
            await self._checkpoint(take, storage_phase="DISCARDED")
        except Exception as exc:  # noqa: BLE001 - a failed removal leaves the take recoverable with its diagnostic
            logger.error("discarding episode %s failed: %s", m.episode_id, exc)
            return await self._retain(take, f"discard failed{self._because(exc)}: {exc}")
        return self._conclude(take)

    async def _abandon_encoders(self, take: _Take) -> bool:
        """Stop the encoders of a take whose data is being removed; whether none is left running.

        Only for a discard and for a take that failed to start. A take that is kept, or that may be recovered,
        never comes here: its encoders are finished by ``seal`` or ``abort``, and a failure of those stands
        (``_retain``). Runs on the take's storage thread, where each step of stopping an encoder waits a
        bounded time. When one cannot be confirmed gone the take is marked and its data stays; a later discard
        tries again.
        """
        if take.recorder is None:
            # A take whose recorder was never made started no encoder.
            take.released = True
        if take.released:
            return True
        try:
            take.released = await self._call(take, take.recorder.abandon)
        except Exception as exc:  # noqa: BLE001 - the storage thread itself failed; nothing was confirmed
            logger.error("stopping the encoders of %s failed: %s", take.episode_id, exc)
        take.unstoppable = not take.released
        return take.released

    async def _interrupt_impl(self, take: _Take, reason: str) -> EpisodeResult:
        """Close admission, let whatever was already accepted finish writing, then retain
        (never delete) the take's output as recovery-required -- the external-pipeline
        counterpart to ``_stop_impl``'s own write-failure path, which already calls
        ``_retain`` for a reason the service detected itself."""
        take.admission_closed = True
        take.wake.set()
        if take.worker is not None:
            await asyncio.wait({take.worker})
        found = take.error
        if not found:
            result = await self._retain(take, reason)
        else:
            # What the recorder itself found (a write that failed) is kept beside the caller's reason, in the
            # record and in the result: it is often the cause of it, and the only note that says what was wrong
            # with the disk.
            take.manifest.issues = [*take.manifest.issues, found]
            result = await self._retain(take, reason)
            result = replace(result, issues=(found, *result.issues))
        # After the take is retained, so that the log never holds up the release of its encoders.
        await self._log_refusal(take, "live_abort", "interrupted", [reason, *([found] if found else [])])
        return result

    def _because(self, exc: BaseException) -> str:
        """The storage problem behind a failure as a mark for a recorder note, or nothing.

        The mark goes right after the note's own first words (``write failed [storage: full]: ...``), where a
        reader of the note can find it without reading the system's text that follows. It is written only for
        a failure on a file under this recorder's output.
        """
        problem = storage_problem(exc, self._config.output_root)
        return f" [storage: {problem}]" if problem else ""

    async def _retain(self, take: _Take, message: str) -> EpisodeResult:
        """Keep the take's data and release its encoders; the episode now needs recovery or discard."""
        take.error = message
        m = take.manifest
        if take.unstoppable:
            # Already stopped by force, in vain. Said once, and not as an unconfirmed release, which a discard
            # can still clear.
            if ENCODER_STILL_RUNNING not in message:
                message += f"; {ENCODER_STILL_RUNNING}"
        elif take.recorder is not None and not take.released:
            # The data is kept, so the encoders are finished, never forced: what they wrote is still wanted.
            try:
                take.released = await self._call(take, take.recorder.abort)
            except Exception as exc:  # noqa: BLE001 - release failure is reported; the take stays unreleased
                message += f"; encoder release failed: {exc}"
            if not take.released:
                message += "; encoder release unconfirmed"
        self._note_beat(take)
        m.issues = [*m.issues, message]
        # An interrupted take keeps what it had: the row counts so far, and its pipeline and timing evidence.
        if m.storage_phase == "WRITING":
            m.counts = {s: {"accepted": take.accepted[s], "written": take.written[s]} for s in take.accepted}
        m.evidence = take.evidence_record() or m.evidence
        if m.storage_phase in (*UNRESOLVED_PHASES, "REJECTED"):
            try:
                await self._call(take, write_manifest, self._root(""), m)
            except Exception as exc:  # noqa: BLE001 - the in-memory record still reports the failure
                message += f"; manifest checkpoint failed: {exc}"
        if m.storage_phase == "REJECTED":
            # A rejected take whose discard failed is still a rejected take with data on disk: it stays listed
            # for another discard and goes on blocking nothing.
            self._rejected_kept[m.episode_id] = self._pending_record(m, self._root(m.pending_path), (message,))
        else:
            self._add_pending(m, (message,))
        self._retained[m.episode_id] = take
        if self._take is take:
            self._phase = RecordingPhase.RECOVERY_REQUIRED
        # Why it is pending now, after what the take's record says the beat did: both are news to the caller.
        noted = (BEAT_STOPPED_NOTE,) if take.beat_noted else ()
        return self._result(take, Disposition.RECOVERY_REQUIRED, (*noted, message))

    def _conclude(self, take: _Take) -> EpisodeResult:
        """The take reached a terminal storage phase: clear pending state and return to idle."""
        m = take.manifest
        self._pending.pop(m.episode_id, None)
        self._retained.pop(m.episode_id, None)
        self._rejected_kept.pop(m.episode_id, None)
        if m.storage_phase == "REJECTED" and m.finalization == FINALIZATION_RETAIN:
            # Its data stays on disk until someone removes it, so it is listed from now on.
            self._rejected_kept[m.episode_id] = self._pending_record(m, self._root(m.pending_path))
        disposition = {
            "FINALIZED": Disposition.KEPT,
            "QUARANTINED": Disposition.QUARANTINED,
            "REJECTED": Disposition.REJECTED,
            "DISCARDED": Disposition.DISCARDED,
        }[m.storage_phase]
        result = self._result(take, disposition, tuple(m.issues))
        if self._take is take:
            self._take = None
            self._phase = RecordingPhase.IDLE
            self._hold_for_waiting_take()
        take.executor.shutdown(wait=False)
        return result

    def _result(self, take: _Take, disposition: Disposition, issues: tuple[str, ...]) -> EpisodeResult:
        """Build the immutable result for the take's current state."""
        m = take.manifest
        # Built from the durable, worker-validated assignment: assembling a result does no filesystem I/O, so it
        # cannot fail after the take was already finalized.
        final = None
        if disposition is Disposition.KEPT:
            routed = self._root("").parent / destination_path(m.assignment) if m.assignment else None
            final = routed or self._root(m.final_path)
        quarantined = disposition is Disposition.QUARANTINED
        quarantine = self._root("").parent / quarantine_destination(m) if quarantined else None
        # A resolved rejection has removed its data; an integrity rejection keeps its pending directory.
        removed = disposition is Disposition.DISCARDED or (
            disposition is Disposition.REJECTED and m.finalization == FINALIZATION_REMOVE
        )
        published = disposition is Disposition.KEPT or quarantined
        pending = None if published or removed else self._root(m.pending_path)
        quality = report_from_dict(m.quality) if m.quality else None
        return EpisodeResult(
            m.session_id,
            m.episode_id,
            m.episode_index,
            disposition,
            final,
            pending,
            self._counts(take),
            m.duration_seconds or take.duration(),
            quality,
            issues,
            QcDecision(m.qc_decision) if m.qc_decision else None,
            report_from_dict(m.capture_quality) if m.capture_quality else None,
            m.assignment["slot"] if disposition is Disposition.KEPT and m.assignment else None,
            quarantine,
        )

    def _counts(self, take: _Take) -> tuple[SourceCounts, ...]:
        """Accepted/written counts per source in configured order."""
        return tuple(SourceCounts(s, take.accepted[s], take.written[s]) for s in take.accepted)

    # -- guards -------------------------------------------------------------------

    def _active(self, episode_id: str, verb: str) -> _Take:
        """The current take if it can be asked to ``verb`` now; otherwise a StateError."""
        take = self._take
        if take is None or take.episode_id != episode_id:
            raise StateError(f"no active episode {episode_id!r}")
        if take.operation:
            return take
        self._require_accepting()
        if self._phase is RecordingPhase.RECOVERY_REQUIRED:
            raise StateError(f"episode {episode_id!r} needs recovery; use recover_episode or discard_pending")
        if self._phase is not RecordingPhase.RECORDING:
            raise StateError(f"cannot {verb} while {self._phase.value}")
        return take

    def _require_accepting(self) -> None:
        """Refuse new lifecycle work once close has begun or the session is released (lock no longer held)."""
        if self._closing or self._phase is RecordingPhase.CLOSED or self._session is None:
            raise StateError("service is closing or closed; no new lifecycle commands are accepted")

    def _pending_take(self, episode_id: str, verb: str) -> _Take:
        """The take for an unresolved episode, once no work is running on it."""
        self._require_accepting()
        if self._checking:
            # A take waiting to be resolved is given its place, and its claims are withdrawn, by one worker at a
            # time: never beside the checker.
            raise StateError(f"takes are still being checked; wait for their verdicts before {verb} another")
        if episode_id not in self._pending and episode_id not in self._rejected_kept:
            raise StateError(f"no pending episode {episode_id!r}")
        take = self._retained.get(episode_id)
        if take is not None:
            if not take.idle.is_set():
                raise StateError(
                    f"work on episode {episode_id!r} is still running; wait for it to finish before {verb}"
                )
            return take
        manifest = next((m for m in scan_manifests(self._root(""))[0] if m.episode_id == episode_id), None)
        if manifest is None:
            raise StateError(f"episode {episode_id!r} has no readable manifest")
        take = _Take(manifest, list(self._source_kinds), None)
        take.beat_stalls = self._lock.stalls if self._lock is not None else 0
        for source, counts in manifest.counts.items():
            take.accepted[source] = counts["accepted"]
            take.written[source] = counts["written"]
        # Evidence recorded before the interruption is carried through recovery and flagged as restored.
        stored = manifest.evidence or {}
        take.timing = stored.get("timing")
        session = stored.get("capture_session")
        take.capture_session = {**session, "restored_from_manifest": True} if session is not None else None
        take.calibration = stored.get("calibration")
        self._retained[episode_id] = take
        return take

    # -- close --------------------------------------------------------------------

    async def _close_impl(self) -> CloseResult:
        """Discard an unsaved take, let an accepted stop finish, and settle everything by one deadline."""
        self._closing = True
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._config.close_deadline_seconds
        issues: list[str] = []
        if self._start_task is not None and not self._start_task.done():
            await asyncio.wait({self._start_task}, timeout=max(0.0, deadline - loop.time()))
        take = self._take
        if take is not None and not take.operation and self._phase is RecordingPhase.RECORDING:
            take.operation = "discard"
            take.operating = True
            take.idle.clear()
            take.operation_task = self._own(self._operate(take, self._discard_impl(take)), "close-discard")
        if self._checker is not None and not self._checker.done():
            # Takes handed over are given their verdicts before the session is released: the take that held
            # them back is being discarded above, so nothing keeps them waiting.
            await asyncio.wait({self._checker}, timeout=max(0.0, deadline - loop.time()))
        for target in [t for t in (take, *self._retained.values(), *self._checking.values()) if t is not None]:
            try:
                await asyncio.wait_for(target.idle.wait(), max(0.0, deadline - loop.time()))
            except TimeoutError:
                issues.append(f"{target.episode_id}: work did not settle within the close deadline")
        unfinished = sorted({*self._unreleased(), *self._checking})
        if unfinished:
            issues.append("resources still held; output lock retained")
            self._close_task = None
            self._issues.extend(issues)
            return CloseResult(False, tuple(unfinished), tuple(issues))
        for target in (take, *self._retained.values()):
            if target is not None:
                target.executor.shutdown(wait=False)
        if self._lock is not None:
            self._lock.release()
            self._lock = None
        self._phase = RecordingPhase.CLOSED
        return CloseResult(True, (), tuple(issues))

    def _unreleased(self) -> list[str]:
        """Episodes whose work is still running or whose encoders have not confirmed release."""
        held = []
        for take in (self._take, *self._retained.values()):
            if take is not None and (not take.idle.is_set() or not take.released):
                held.append(take.episode_id)
        return sorted(set(held))
