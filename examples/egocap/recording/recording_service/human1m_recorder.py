# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The Human-1M take format: a recorder that feeds the shard writer, and the operations on its directory.

A pending take is a container directory. ``identity.json`` states the owning episode and ``shard`` is the
writer's destination (its staging sits beside it as ``shard.partial``). ``delivery.json`` holds the sealed
delivery counts that the shard cannot. Only ``shard`` is ever published, so the container is the
take's identity until the rename and is deleted after it.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NoReturn

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from egocap.recording.capture_qc import (
    AVATAR_HAND_LIVENESS,
    CAMERA_FRAME_PARITY,
    CAMERA_MIN_FPS,
    PICO_BODY_JOINTS,
    SUSTAINED_FREEZE,
    TRACKING_GAP,
    TRACKING_GAP_WARNING,
    CaptureQcConfig,
)
from egocap.recording.dataset_check import CheckResult, Outcome, QualityReport
from egocap.recording.episode_layout import (
    IDENTITY_ATTR,
    AlreadyPublished,
    EpisodeManifest,
    episode_dir_names,
    final_dir,
    fsync_dir,
    fsync_tree,
    write_json_atomic,
)
from egocap.recording.episode_store import NumericSourceSpec, VideoSourceSpec

from . import human1m_camera_timing as camera_timing
from .human1m_align import Aligner, AlignmentError, Row
from .human1m_encoder import create_human1m_encoder
from .human1m_fields import (
    MANUS,
    PICO,
    SIDES,
    Human1MError,
    Human1MInputs,
    hand_joints,
    in_camera,
    pose_at,
    source_gaps,
)
from .models import NumericSample, PixelFormat, VideoSample
from .recorder import DataRecorder, TakeContext

logger = logging.getLogger("isaaccapture.egocap.recording.human1m")

KIND = "human1m"
IDENTITY_FILE = "identity.json"
DELIVERY_FILE = "delivery.json"
#: Header of the take ledger; the converter's delivery record is a different file with its own kind. A ledger with
#: neither header key predates them and is read as version 1.
LEDGER_KIND = "take_ledger"
LEDGER_VERSION = 1
SHARD_DIR = "shard"
#: Episode metadata the shard declares; one the take does not know is delivered as an explicit null.
REQUIRED_METADATA = (
    "rig_id",
    "collector_id",
    "scene_id",
    "scene",
    "environment",
    "country",
    "capture_privacy",
    "task_diversity_id",
)
VIDEO_PREFIX = "observation.images."
#: How long a refused call waits for the writer's first refusal finding, which is delivered asynchronously.
REFUSAL_WAIT_S = 1.0
#: How long a frame may wait for the writer to have capacity before the take fails.
FRAME_WAIT_S = 10.0
_FRAME_POLL_S = 0.005
# The recording source that feeds each declared hand-device type.
_DEVICE_SOURCES = {"glove": "manus_glove", "controller": "pico_controller"}
#: Geometry of a hand that carries none.
_NO_POSITIONS = np.zeros((21, 3))
_NO_ROTATIONS = np.zeros((21, 4))


def _writer():
    """The shard writer module, imported on first use so the native path never needs its dependencies."""
    from data_quality_toolkit.human1m import writer

    return writer


class Human1MDataRecorder:
    """Records one take: aligned rows to the shard writer, each chosen image to its encoder once."""

    def __init__(
        self,
        context: TakeContext,
        inputs: Human1MInputs,
        *,
        make_encoder: Callable[..., Any] = create_human1m_encoder,
        begin_shard: Callable[..., Any] | None = None,
    ) -> None:
        """Declare the take; nothing is created until :meth:`start`."""
        self._ctx = context
        self._inputs = inputs
        self._make_encoder = make_encoder
        self._begin_shard = begin_shard
        self._views = {v.name: v for v in context.video_sources}
        reference = inputs.reference_view
        if reference not in self._views:
            raise Human1MError(f"reference view {reference!r} is not a recorded camera")
        self._reference = reference
        rate = self._views[reference].fps
        self._aligner = Aligner(
            reference,
            rate,
            [n for n in self._views if n != reference],
            [s.name for s in context.numeric_sources],
            offsets=inputs.offsets,
        )
        self._lock = threading.Lock()
        self._findings: list[Any] = []
        self._shard = None
        self._episode = None
        self._encoders: dict[str, Any] = {}
        self._frames: dict[str, int] = {}
        self._rows = 0
        # Sides whose glove joints and controller wrist pose were used in an accepted row; fixes the hand source.
        self._glove_sides: set[str] = set()
        self._published = False
        self._timing = (
            camera_timing.CameraTimingAccumulator(self._views) if inputs.camera_time_basis is not None else None
        )
        self._encoder_released: dict[str, bool] = {}

    @property
    def container(self) -> Path:
        """The take's pending directory."""
        return self._ctx.pending_dir

    @property
    def findings(self) -> list[Any]:
        """Every validation finding the writer delivered so far."""
        with self._lock:
            return list(self._findings)

    def _on_finding(self, finding: Any) -> None:
        with self._lock:
            self._findings.append(finding)

    def _refusals(self) -> str:
        """The writer's refusal findings, for the error of a call it refused; findings arrive asynchronously."""
        deadline = time.monotonic() + REFUSAL_WAIT_S
        while True:
            rejected = [f for f in list(self.findings) if f.effect == "input_rejected"]
            if rejected or time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        return "; ".join(f"{f.code}: {f.message}" for f in rejected) or "no finding was delivered yet"

    def _video_id(self, name: str) -> str:
        """The video ID of camera ``name``: the mapped one, else ``main`` for the reference, else its name."""
        mapped = self._inputs.view_ids.get(name)
        return mapped or VIDEO_PREFIX + ("main" if name == self._reference else name)

    @property
    def calibration(self) -> dict[str, Any] | None:
        """What the take's calibration was read from, for the service to keep in the take's manifest evidence."""
        return dict(self._inputs.provenance) or None

    def _intrinsics(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Each view's calibration entry (None without intrinsics) and the features binding it to its frame."""
        views: dict[str, Any] = {}
        features: dict[str, Any] = {}
        raw = (self._inputs.calibration or {}).get("views") or {}
        for name, spec in self._views.items():
            video_id, given = self._video_id(name), self._inputs.intrinsics.get(name)
            if given is None:
                views[video_id] = None
                continue
            if video_id in raw:
                # Two statements of one camera's intrinsics could disagree with the size and shape checked here.
                raise Human1MError(f"{name}: intrinsics are given both typed and in the raw calibration views")
            # They describe the delivered pixels, so another size is refused before anything is written.
            if (given.width, given.height) != (spec.width, spec.height):
                raise Human1MError(
                    f"{name}: the intrinsics describe {given.width}x{given.height} pixels, "
                    f"the camera delivers {spec.width}x{spec.height}"
                )
            views[video_id] = {
                "model": given.model,
                "parameter_names": list(given.parameter_names),
                "intrinsics": list(given.values),
            }
            features[f"camera_intrinsics/{video_id.removeprefix(VIDEO_PREFIX)}"] = {
                "shape": [len(given.values)],
                "frame": {"width": spec.width, "height": spec.height},
            }
        return views, features

    def start(self) -> None:
        """Open the shard and episode and start one encoder per camera at the writer's reserved paths."""
        # Direct construction can skip admission, so the inputs and sources are held to the same rules here.
        missing = self._inputs.missing() + source_gaps(
            (s.name for s in self._ctx.numeric_sources), self._views, self._reference
        )
        if missing:
            # Take-invariant inputs are checked once, before the writer or any encoder exists.
            raise Human1MError("missing: " + ", ".join(missing))
        inputs = self._inputs
        self._head_T_camera = np.asarray(inputs.head_T_camera, dtype=np.float64)
        self._glove = {s: np.asarray(inputs.controller_T_glove[s], dtype=np.float64) for s in SIDES}
        self._basis = np.asarray(inputs.joint_basis, dtype=np.float64)
        manifest = self._ctx.manifest
        begin = self._begin_shard or _writer().begin_shard
        fps = self._views[self._reference].fps
        views, features = self._intrinsics()
        config = {
            "layout": "collection",
            "fps": int(round(fps)),
            "views": [self._video_id(n) for n in self._views],
        }
        if features:
            config["calibration_features"] = features
        self._shard = begin(self.container / SHARD_DIR, config, on_validation=self._on_finding)
        if self._shard is None:
            raise Human1MError("the writer refused the shard: " + self._refusals())
        metadata = {key: None for key in REQUIRED_METADATA}
        metadata.update({"task": manifest.task, **dict(self._inputs.metadata)})
        metadata["episode_id"] = manifest.episode_id
        calibration = {"extrinsics": {}, **(self._inputs.calibration or {})}
        calibration["views"] = {**views, **dict(calibration.get("views") or {})}
        self._episode = self._shard.begin_episode(
            metadata, calibration, unavailable_fields=sorted(self._inputs.unavailable_fields)
        )
        if self._episode is None:
            self._discard_shard()
            raise Human1MError("the writer refused the episode: " + self._refusals())
        for name, spec in self._views.items():
            path = self._episode.reserve_video_path(self._video_id(name))
            options = {"video_encoder_options": spec.encoder_options} if spec.encoder_options else None
            # Rows come at the reference rate, so every view is encoded at the delivery cadence.
            self._encoders[name] = self._make_encoder(
                spec.encoder, str(path), spec.width, spec.height, fps, source_config=options
            )
            self._frames[name] = 0

    def append(self, sample: NumericSample | VideoSample) -> None:
        """Consume one sample; every row it completes is delivered before this returns."""
        if self._timing is not None and isinstance(sample, VideoSample):
            # Before alignment and before any lag correction: every accepted camera sample, used or not.
            self._timing.add(sample.source, sample.capture_time)
        try:
            rows = self._aligner.push(sample)
        except AlignmentError as error:
            self._reject(error.code, str(error), error.source)
        for row in rows:
            self._deliver(row)

    def _reject(self, code: str, message: str, source: str) -> NoReturn:
        """Report a source that cannot supply the next row through the writer's callback and stop the take."""
        self._shard.emit(
            code,
            message,
            phase="observation",
            effect="publication_blocked",
            episode=self._episode,
            frame_index=self._rows,
            source_id=source,
        )
        raise Human1MError(message)

    def _deliver(self, row: Row) -> None:
        """Write one row: the camera pose, both hands, then the images."""
        pico, glove, exposure = row.numeric[PICO], row.numeric[MANUS], row.reference
        label = None
        if not self._inputs.labels_unavailable:
            label = self._inputs.hand_evidence(self._reference, exposure.continuity, exposure.source_sequence)
        if not self._inputs.labels_unavailable and (
            label is None or any(s not in label.mask or s not in label.confidence for s in SIDES)
        ):
            self._reject(
                "observation.label",
                f"no hand label for exposure {exposure.continuity}/{exposure.source_sequence}",
                self._reference,
            )
        camera = pose_at(pico, "head_pose") @ self._head_T_camera
        frame = self._begin_frame(row)
        try:
            self._write(frame, row, "observation.state.camera_position", camera[:3, 3])
            self._write(
                frame, row, "observation.state.camera_rotation", Rotation.from_matrix(camera[:3, :3]).as_quat()
            )
            camera_inverse = None  # computed once, and only if a hand has geometry
            tracked: set[str] = set()
            for side in SIDES:
                confidence = 1.0 if label is None else label.confidence[side]
                try:
                    joints = hand_joints(glove, side) if confidence != 0.0 else None
                except ValueError as error:
                    self._reject("observation.tracking", str(error), MANUS)
                if joints is None and label is None:
                    # No confidence exists to carry a failed hand as the zero sentinel.
                    self._reject(
                        "observation.tracking",
                        f"{side}_hand_joints: tracking failed and no confidence is recorded to carry it",
                        MANUS,
                    )
                if joints is None:
                    # The format's sentinel: no geometry, whatever the glove reported or lost.
                    positions, rotations, confidence = _NO_POSITIONS, _NO_ROTATIONS, 0.0
                else:
                    if camera_inverse is None:
                        camera_inverse = np.linalg.inv(camera)
                    tracked.add(side)
                    chain = camera_inverse @ pose_at(pico, f"{side}_pose") @ self._glove[side]
                    positions, rotations = in_camera(chain, joints, self._basis)
                self._write(frame, row, f"observation.state.hand_{side}_cam", positions)
                self._write(frame, row, f"observation.state.hand_{side}_cam_rotation", rotations)
                if label is not None:
                    self._write(frame, row, f"{side}_hand_mask", label.mask[side])
                    self._write(frame, row, f"{side}_hand_confidence", confidence)
            if not frame.end():
                raise Human1MError(f"the writer refused row {row.index}: {self._refusals()}")
        except BaseException:
            frame.discard()
            raise
        self._rows += 1
        self._glove_sides |= tracked
        for name, image in {self._reference: exposure, **row.views}.items():
            self._write_image(name, image)

    def _write(self, frame, row: Row, name: str, value) -> None:
        if not frame.write(name, value):
            raise Human1MError(f"the writer refused {name} of row {row.index}: {self._refusals()}")

    def _write_image(self, name: str, sample: VideoSample) -> None:
        try:
            self._encoders[name].write(self._bgr(sample))
        except Exception as exc:
            # The writer reports the encoder's own reason; the take is over either way.
            self._episode.submit_video_file(self._video_id(name), failure_reason=f"encoder stopped: {exc}")
            raise
        self._frames[name] += 1

    def _begin_frame(self, row: Row):
        deadline = time.monotonic() + FRAME_WAIT_S
        while True:
            try:
                frame = self._episode.begin_frame(row.index, row.time)
                if frame is None:
                    raise Human1MError(f"the writer refused row {row.index}: {self._refusals()}")
                return frame
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Human1MError(f"the writer accepted no row {row.index} within {FRAME_WAIT_S} s") from None
                time.sleep(_FRAME_POLL_S)

    @staticmethod
    def _bgr(sample: VideoSample):
        return (
            cv2.cvtColor(sample.image, cv2.COLOR_RGB2BGR)
            if sample.pixel_format is PixelFormat.RGB8
            else sample.image
        )

    def seal(self) -> dict[str, int]:
        """Resolve what remains, close the encoders, submit the videos and publish the shard."""
        try:
            rows = self._aligner.finish()
        except AlignmentError as error:
            self._reject(error.code, str(error), error.source)
        for row in rows:
            self._deliver(row)
        if not self._release(abandon=False):
            raise Human1MError("a video encoder did not confirm its release")
        assert self._episode is not None and self._shard is not None
        for name in self._views:
            if not self._episode.submit_video_file(self._video_id(name), self._frames[name]):
                raise Human1MError(f"the writer refused the video of {name}: {self._refusals()}")
        episode_ended = self._episode.end_episode()
        # end_shard() still runs when the episode was not accepted, so the writer closes and drains.
        published = self._shard.end_shard(data_sources=self._data_sources())
        blocking = [f for f in self.findings if f.effect == "publication_blocked"]
        if not episode_ended and not blocking:
            raise Human1MError("the writer did not accept the episode: " + self._refusals())
        if blocking or not published:
            raise Human1MError(
                "the writer blocked publication: "
                + ("; ".join(f"{f.code}: {f.message}" for f in blocking) or "no verified shard was published")
            )
        ledger = self._aligner.ledger()
        if self._timing is not None:
            self._write_camera_timing(ledger)
        self._published = True
        self._write_delivery(ledger)
        return {name: entry.consumed for name, entry in ledger.items()}

    def _data_sources(self) -> dict[str, Any] | None:
        """The hardware that supplied each tracked side's hands (glove joints and the controller's wrist pose), or
        ``None`` when no hand was tracked."""
        devices = []
        for side in SIDES:
            if side in self._glove_sides:
                devices.append({"type": "glove", "manufacturer": "Manus", "side": side})
                devices.append({"type": "controller", "manufacturer": "PICO", "side": side})
        return {"hands": {"type": "hardware", "devices": devices}} if devices else None

    def _write_camera_timing(self, ledger: Mapping[str, Any]) -> None:
        """Write the camera timing summary into the published shard and hold it to what was recorded."""
        for name, count in self._timing.counts().items():
            entry = ledger.get(name)
            if entry is None or entry.consumed != count:
                raise Human1MError(f"the camera sample count of {name!r} disagrees with the aligner's ledger")
        rows = self._timing.rows(self._ctx.manifest.episode_id, self._inputs.camera_time_basis)
        identity = self.container / IDENTITY_FILE
        shard = self.container / SHARD_DIR
        camera_timing.seal(identity, shard, rows)
        qualified = sum(r.basis != "unavailable" for r in rows)
        omitted = len(self._views) - len(rows)
        logger.info(
            "camera timing summary: %d qualified, %d unavailable, %d omitted",
            qualified,
            len(rows) - qualified,
            omitted,
        )

    def _write_delivery(self, ledger: Mapping[str, Any]) -> None:
        record = {
            "record_kind": LEDGER_KIND,
            "schema_version": LEDGER_VERSION,
            "rows": self._rows,
            "frames": dict(self._frames),
            "reference": self._reference,
            "video_ids": {n: self._video_id(n) for n in self._views},
            "ledger": {
                n: {"consumed": e.consumed, "selected": e.selected, "unused": e.unused} for n, e in ledger.items()
            },
            "findings": [
                {"code": f.code, "effect": f.effect, "message": f.message, "rule_version": f.rule_version}
                for f in self.findings
            ],
        }
        write_json_atomic(self.container / DELIVERY_FILE, record)
        fsync_tree(self.container)

    def _release(self, *, abandon: bool) -> bool:
        confirmed = True
        for name, encoder in self._encoders.items():
            # release() may set its own closed flag before raising; a second no-op is no confirmation.
            if name in self._encoder_released and (self._encoder_released[name] or not abandon):
                confirmed = self._encoder_released[name] and confirmed
                continue
            try:
                ok = encoder.abandon() if abandon else encoder.release()
                self._encoder_released[name] = ok is not False
            except Exception:  # noqa: BLE001 - one encoder that fails must not hide the others
                logger.exception("releasing the encoder of %s failed", name)
                self._encoder_released[name] = False
            confirmed = self._encoder_released[name] and confirmed
        return confirmed

    def abort(self) -> bool:
        """Release a take whose record is kept; True only when every encoder and the writer's threads are gone.

        The take's manifest already names the interruption, and the writer's only cleanup of an unfinished shard
        deletes its staging, so nothing of the shard is kept.
        """
        return self._stop(abandon=False)

    def abandon(self) -> bool:
        """Stop the encoders unfinished and delete the shard's staging, for a take whose data is going."""
        return self._stop(abandon=True)

    def _stop(self, *, abandon: bool) -> bool:
        gone = self._release(abandon=abandon)
        # Live encoders still own their reserved files; never remove staging while release is unconfirmed.
        if gone and not self._published:
            gone = self._discard_shard()
        return gone

    def _discard_shard(self) -> bool:
        if self._shard is None:
            return True
        try:
            removed = self._shard.discard()
        except Exception:  # noqa: BLE001 - the caller keeps the take and may call again
            logger.exception("discarding the shard failed")
            return False
        if not removed:
            logger.error("the writer could not remove the shard's staging directory")
        return removed


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _ledger_header_problem(record: Mapping[str, Any]) -> str | None:
    """Why ``delivery.json`` is not a take ledger this code reads, or None. A record with neither header key
    present is a ledger written before the header existed; a key present with any value is judged as written."""
    has_kind, has_version = "record_kind" in record, "schema_version" in record
    if not has_kind and not has_version:
        return None
    if has_kind != has_version:
        missing = "schema_version" if has_kind else "record_kind"
        return f"the delivery record has a partial header: {missing} is missing"
    kind, version = record["record_kind"], record["schema_version"]
    if kind != LEDGER_KIND:
        return f"the delivery record is a {kind!r} record, not {LEDGER_KIND!r}"
    if type(version) is not int or version != LEDGER_VERSION:
        return f"the delivery record's schema_version {version!r} is not supported (supported: {LEDGER_VERSION})"
    return None


def shard_identity(shard: Path) -> str | None:
    """The episode ID in a published shard's episode table, or None when it cannot be read."""
    try:
        import pyarrow.parquet as pq
        from data_quality_toolkit.human1m import schema

        table = pq.read_table(
            shard / schema.EPISODES_PATH.format(chunk_index=0, file_index=0), columns=["episode_id"]
        )
        ids = table.column("episode_id").to_pylist()
        return ids[0] if len(ids) == 1 else None
    except Exception:  # noqa: BLE001 - an unreadable shard states no owner
        return None


def _video_properties(shard: Path, video_id: str) -> tuple[int, int, int] | None:
    """Width, height and frame count the closed MP4 states, or None when it cannot be opened."""
    from data_quality_toolkit.human1m import schema

    path = shard / schema.VIDEO_PATH.format(video_key=video_id, chunk_index=0, file_index=0)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        return (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def _video_issues(shard: Path, name: str, delivery: Mapping[str, Any], rows: int) -> list[str]:
    video_id = delivery.get("video_ids", {}).get(name)
    found = _video_properties(shard, video_id) if video_id else None
    if found is None:
        return [f"{name}: the video was not published or cannot be opened"]
    written = delivery.get("frames", {}).get(name)
    if found[2] != written or found[2] != rows:
        return [f"{name}: the video holds {found[2]} frames, delivery wrote {written} for {rows} rows"]
    return []


class Human1MFormat:
    """Operations on a Human-1M take's directories. ``inputs_for`` supplies the take's private inputs."""

    kind = KIND

    def __init__(self, inputs_for: Callable[[EpisodeManifest], Human1MInputs] | None = None) -> None:
        """Hold the provider of each take's :class:`Human1MInputs`; none supplies no inputs."""
        self._inputs_for = inputs_for or (lambda manifest: Human1MInputs())
        # The one admitted-but-not-yet-opened take's inputs: a service runs one take at a time.
        self._admitted: tuple[str, Human1MInputs] | None = None

    # -- paths ------------------------------------------------------------------------------------------------
    @staticmethod
    def _pending(session_path: Path, manifest: EpisodeManifest) -> Path:
        name, _ = episode_dir_names(manifest.episode_index)
        path = session_path / manifest.pending_path
        if manifest.pending_path != name or path.is_symlink():
            raise ValueError(f"manifest path {manifest.pending_path!r} is not the canonical {name!r}")
        return path

    def unavailable(self, manifest: EpisodeManifest) -> list[str]:
        """What the take's take-invariant inputs lack, so it is refused before anything is written."""
        # Cleared first, so a refused or failed preparation leaves nothing for a later take to pick up.
        self._admitted = None
        inputs = self._inputs_for(manifest)
        # Judged on the manifest, before it is written; the inputs are kept so the take records what was checked.
        sources = manifest.sources
        missing = inputs.missing() + source_gaps(
            (d["name"] for d in sources if d["kind"] != "video"),
            (d["name"] for d in sources if d["kind"] == "video"),
            inputs.reference_view,
        )
        if not missing:
            self._admitted = (manifest.episode_id, inputs)
        return missing

    def open_recorder(self, context: TakeContext) -> DataRecorder:
        """Create the container with its identity, and the recorder that fills it."""
        manifest = context.manifest
        # Consumed before any write, so the take is recorded against the read it was admitted with. A provider
        # failure, incomplete inputs or an unrecorded reference view are all refused before the container exists.
        admitted, self._admitted = self._admitted, None
        inputs = admitted[1] if admitted and admitted[0] == manifest.episode_id else self._inputs_for(manifest)
        missing = inputs.missing()
        if missing:
            raise Human1MError("missing: " + ", ".join(missing))
        # Built first: its constructor refuses a reference view the take does not record.
        recorder = Human1MDataRecorder(context, inputs)
        context.pending_dir.mkdir()
        # The request, when there is one, is in the same atomic write: recovery can tell a missing summary from
        # none asked for.
        identity: dict[str, Any] = {IDENTITY_ATTR: manifest.episode_id}
        if inputs.camera_time_basis is not None:
            identity[camera_timing.BLOCK] = {"requested": True}
        write_json_atomic(context.pending_dir / IDENTITY_FILE, identity)
        fsync_tree(context.pending_dir)
        fsync_dir(context.pending_dir.parent)
        return recorder

    # -- checks -----------------------------------------------------------------------------------------------
    def check_integrity(
        self,
        pending_dir: Path,
        numeric: tuple[NumericSourceSpec, ...],
        video: tuple[VideoSourceSpec, ...],
        required_sources: tuple[str, ...],
        expected_counts: Mapping[str, int],
        stand_aside: Callable[[], None] | None = None,
        posed_rows: Mapping[str, tuple[str, ...]] | None = None,
    ) -> QualityReport:
        """The published shard is present, owned, and agrees with the delivery record and every required source.

        ``posed_rows`` is not read: the delivery record counts the samples that reached the dataset, and a
        sample without a pose is not told apart there.
        """
        issues: list[str] = []
        delivery = _read_json(pending_dir / DELIVERY_FILE)
        shard = pending_dir / SHARD_DIR
        if delivery is None:
            issues.append("the delivery record is missing or unreadable")
        elif problem := _ledger_header_problem(delivery):
            issues.append(problem)
            delivery = None
        if not shard.is_dir():
            issues.append("the shard was not published")
        elif (pending_dir / (SHARD_DIR + ".partial")).exists():
            issues.append("staging was left beside the published shard")
        elif delivery is not None:
            issues.extend(self._compare(pending_dir, delivery, video, required_sources, expected_counts))
            try:
                camera_timing.verify(pending_dir / IDENTITY_FILE, shard, shard_identity(shard) or "")
            except Human1MError as exc:
                issues.append(str(exc))
        outcome = Outcome.FAILED if issues else Outcome.PASSED
        result = CheckResult("human1m_integrity", outcome, tuple(issues))
        return QualityReport(outcome, tuple(issues), (), (result,))

    @staticmethod
    def _compare(
        pending_dir: Path,
        delivery: Mapping[str, Any],
        video: tuple[VideoSourceSpec, ...],
        required: tuple[str, ...],
        expected: Mapping[str, int],
    ) -> list[str]:
        import pyarrow.parquet as pq
        from data_quality_toolkit.human1m import schema

        shard = pending_dir / SHARD_DIR
        try:
            rows = pq.ParquetFile(shard / schema.DATA_PATH.format(chunk_index=0, file_index=0)).metadata.num_rows
        except Exception:  # noqa: BLE001 - the exception text can carry a local path; operator lines must not
            return ["the observation table cannot be read"]
        issues = []
        if rows != delivery.get("rows"):
            issues.append(f"the observation table has {rows} rows, delivery recorded {delivery.get('rows')}")
        ledger = delivery.get("ledger", {})
        for name, count in expected.items():
            entry = ledger.get(name)
            if entry is None or entry["consumed"] != count:
                issues.append(f"{name}: consumed {entry and entry['consumed']} of {count} appended samples")
        for name in required:
            entry = ledger.get(name)
            if entry is None or entry["selected"] <= 0:
                issues.append(f"{name}: no sample reached the dataset")
        for spec in video:
            issues.extend(_video_issues(shard, spec.name, delivery, rows))
        owner = Human1MFormat._marker(pending_dir)
        if owner is None or shard_identity(shard) != owner:
            issues.append("the episode table's owner is not the take's")
        return issues

    def check_capture(self, pending_dir: Path, policy: CaptureQcConfig) -> QualityReport:
        """Judge what the shard shows (duration, encoded size); every other enabled check is named unmeasurable."""
        results: list[CheckResult] = []
        warnings: list[str] = []
        delivery = _read_json(pending_dir / DELIVERY_FILE) or {}
        shard = pending_dir / SHARD_DIR
        if policy.duration_limits_s is not None:
            results.append(self._duration(shard, policy, warnings))
        for name, size in policy.camera_expected_size:
            results.append(self._size(shard, name, size, delivery, warnings))
        for name in self._unmeasurable(policy):
            issue = f"{name} cannot be measured: a Human-1M take holds aligned rows, not the raw streams"
            results.append(CheckResult(name, Outcome.ERROR, (issue,)))
        issues = tuple(i for r in results for i in r.issues)
        order = (Outcome.ERROR, Outcome.FAILED)
        outcome = next((o for o in order if any(r.outcome is o for r in results)), Outcome.PASSED)
        return QualityReport(outcome, issues, tuple(warnings), tuple(results))

    @staticmethod
    def _unmeasurable(policy: CaptureQcConfig) -> list[str]:
        # The service's decision recognizes canonical gate names; a different label silently becomes advisory.
        named = {
            # Gate switches are independent of source declarations; a disabled gate cannot hold publication.
            CAMERA_MIN_FPS: policy.camera_min_fps_enabled and bool(policy.camera_expected_fps),
            CAMERA_FRAME_PARITY: bool(policy.camera_parity),
            SUSTAINED_FREEZE: policy.freeze_enabled and bool(policy.pose_streams),
            AVATAR_HAND_LIVENESS: bool(policy.avatar_hand_sources),
            PICO_BODY_JOINTS: policy.pico_body is not None,
            (TRACKING_GAP if policy.tracking_gap_marks_bad else TRACKING_GAP_WARNING): bool(
                policy.tracking_gap_sources
            ),
        }
        return [name for name, enabled in named.items() if enabled]

    @staticmethod
    def _duration(shard: Path, policy: CaptureQcConfig, warnings: list[str]) -> CheckResult:
        import pyarrow.parquet as pq
        from data_quality_toolkit.human1m import schema

        try:
            stamps = pq.read_table(
                shard / schema.DATA_PATH.format(chunk_index=0, file_index=0), columns=["timestamp"]
            ).column("timestamp")
            seconds = float(stamps[len(stamps) - 1].as_py())
        except Exception as exc:  # noqa: BLE001
            return CheckResult("duration", Outcome.ERROR, (f"the take's duration cannot be read: {exc}",))
        low, high = policy.duration_limits_s
        if low <= seconds <= high:
            return CheckResult("duration", Outcome.PASSED, measurements={"duration_s": seconds})
        issue = f"the take lasts {seconds:.1f} s, outside {low}-{high} s"
        if policy.duration_marks_bad:
            return CheckResult("duration", Outcome.FAILED, (issue,), measurements={"duration_s": seconds})
        warnings.append(issue)
        return CheckResult("duration", Outcome.PASSED, measurements={"duration_s": seconds})

    @staticmethod
    def _size(shard: Path, name: str, size: Any, delivery: Mapping[str, Any], warnings: list[str]) -> CheckResult:
        video_id = delivery.get("video_ids", {}).get(name)
        found = _video_properties(shard, video_id) if video_id else None
        if found is None:
            return CheckResult(f"size:{name}", Outcome.ERROR, (f"{name}: the encoded video cannot be read",))
        if size is not None and tuple(found[:2]) != tuple(size):
            warnings.append(f"{name}: encoded {found[0]}x{found[1]}, expected {size[0]}x{size[1]}")
        return CheckResult(f"size:{name}", Outcome.PASSED)

    # -- late attributes, locate, publish, remove ---------------------------------------------------------------
    def write_attributes(self, episode_dir: Path, attributes: dict[str, object]) -> None:
        """Mark a take recorded from a generated source in its shard's info; nothing else of the attributes has a
        place there. When the take names which sources were generated (``synthetic_sources``), each declared hand
        device and each camera view is marked ``mock`` true or false by its own source; otherwise only the
        take-level marker is written and the devices and cameras say nothing. A real or unknown take is left as it
        is, and repeating the call changes nothing."""
        if attributes.get("synthetic_capture") is not True:
            return
        from data_quality_toolkit.human1m import schema

        info_path = episode_dir / SHARD_DIR / "meta" / "info.json"
        info = _read_json(info_path)
        if info is None:
            raise Human1MError(f"the shard's info file cannot be read: {info_path}")
        from data_quality_toolkit.human1m import data_sources

        extensions = dict(info.get(schema.EXTENSION_KEY) or {})
        declared = extensions.get(data_sources.KEY)
        marked = declared
        if isinstance(declared, dict) and isinstance(declared.get("hands"), dict):
            hands = declared["hands"]
            generated = attributes.get("synthetic_sources")
            devices = (
                [
                    {**d, "mock": _DEVICE_SOURCES.get(d.get("type")) in generated}
                    for d in hands.get("devices", [])
                    if isinstance(d, dict)
                ]
                if isinstance(generated, list)
                else []
            )
            if devices:
                marked = {**declared, "hands": {**hands, "devices": devices}}
        cameras = self._camera_mocks(episode_dir, attributes.get("synthetic_sources"))
        if cameras:
            marked = {**(marked or {"version": data_sources.VERSION}), data_sources.CAMERAS: cameras}
        if extensions.get(schema.MOCK_DATA_KEY) is True and marked == declared:
            return
        if marked is not None:
            extensions[data_sources.KEY] = marked
        info[schema.EXTENSION_KEY] = {**extensions, schema.MOCK_DATA_KEY: True}
        write_json_atomic(info_path, info)

    @staticmethod
    def _camera_mocks(episode_dir: Path, generated: object) -> dict[str, dict[str, bool]]:
        """Per view ID, whether its camera was a generated source; empty unless the take names its generated
        sources and its delivery record maps every source to a view."""
        video_ids = (_read_json(episode_dir / DELIVERY_FILE) or {}).get("video_ids")
        if not isinstance(generated, list) or not isinstance(video_ids, dict) or not video_ids:
            return {}
        return {str(view): {"mock": name in generated} for name, view in video_ids.items()}

    def _owned_container(self, pending: Path, manifest: EpisodeManifest) -> None:
        identity = self._marker(pending)
        if identity == manifest.episode_id:
            return
        removal = manifest.discard_requested or (
            manifest.storage_phase == "CHECKED" and manifest.finalization == "REMOVE"
        )
        if identity is not None or not (
            manifest.storage_phase == "WRITING" or (removal and not any(pending.iterdir()))
        ):
            raise PermissionError(f"{pending} is not owned by episode {manifest.episode_id!r}")

    def locate(self, session_path: Path, manifest: EpisodeManifest) -> str:
        """``"pending"`` while the container holds the take, ``"final"`` once the shard is published."""
        pending = self._pending(session_path, manifest)
        final = final_dir(session_path, manifest)
        if pending.exists():
            if final.exists():
                # An interrupted publication leaves the container behind a shard that already moved.
                if (pending / SHARD_DIR).exists() or shard_identity(final) != manifest.episode_id:
                    raise FileExistsError(f"both {pending} and {final} exist; refusing to choose")
                return "final"
            self._owned_container(pending, manifest)
            return "pending"
        if final.exists():
            if shard_identity(final) != manifest.episode_id:
                raise FileExistsError(f"{final} exists but is not owned by episode {manifest.episode_id!r}")
            return "final"
        raise FileNotFoundError(f"neither {pending} nor {final} exists")

    @staticmethod
    def _marker(pending: Path) -> str | None:
        """The episode ID the container's ownership marker names, or None when it is absent or unreadable."""
        return (_read_json(pending / IDENTITY_FILE) or {}).get(IDENTITY_ATTR)

    def _destroy_published_container(
        self, session_path: Path, pending: Path, final: Path, manifest: EpisodeManifest
    ) -> None:
        """Delete what the container still holds after the shard moved; safe to run again after any partial run.

        Contents go first and the ownership marker last, so every interrupted state still names its owner. The
        marker and the published shard are checked again before every deletion; an empty directory holds nothing
        and needs no marker, which is the only state a crash between the marker and the directory can leave.
        """
        while pending.exists():
            children = sorted(pending.iterdir(), key=lambda child: child.name == IDENTITY_FILE)
            if not children:
                pending.rmdir()
                break
            # Re-verified per step: an owner that changed since the last step ends the cleanup untouched.
            if self._marker(pending) != manifest.episode_id or shard_identity(final) != manifest.episode_id:
                raise PermissionError(f"{pending} is not owned by episode {manifest.episode_id!r}")
            child = children[0]
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        fsync_dir(session_path)

    def finalize(self, session_path: Path, manifest: EpisodeManifest) -> Path:
        """Rename only the shard to its final place, then delete the container; repeatable after a crash."""
        pending = self._pending(session_path, manifest)
        final = final_dir(session_path, manifest)
        shard = pending / SHARD_DIR
        if not shard.exists():
            if final.exists() and shard_identity(final) == manifest.episode_id:
                # The rename already happened; only the container is left to clear. What it holds about the
                # camera timing is checked against the published shard first.
                camera_timing.verify(pending / IDENTITY_FILE, final, manifest.episode_id)
                self._destroy_published_container(session_path, pending, final, manifest)
                return final
            raise FileNotFoundError(f"{shard} is not published")
        if final.exists():
            raise FileExistsError(f"both {shard} and {final} exist; refusing to overwrite")
        # Ownership of both the container and the shard is checked right before the rename that publishes it.
        if self._marker(pending) != manifest.episode_id or shard_identity(shard) != manifest.episode_id:
            raise PermissionError(f"{shard} is not owned by episode {manifest.episode_id!r}")
        camera_timing.verify(pending / IDENTITY_FILE, shard, manifest.episode_id)
        final.parent.mkdir(parents=True, exist_ok=True)
        shard.rename(final)
        fsync_dir(final.parent)
        camera_timing.published(pending / IDENTITY_FILE, final)
        self._destroy_published_container(session_path, pending, final, manifest)
        return final

    def discardable_pending(self, session_path: Path, manifest: EpisodeManifest) -> Path | None:
        """Validate container ownership before a discard intent; published output can never be discarded."""
        pending = self._pending(session_path, manifest)
        if manifest.storage_phase in ("FINALIZED", "QUARANTINED"):
            raise AlreadyPublished("the take is finalized output and is never deleted by discard")
        # An owned pending container can be discarded even when the proposed final destination is unusable.
        if pending.exists():
            self._owned_container(pending, manifest)
            if manifest.storage_phase == "CHECKED" and not (pending / SHARD_DIR).exists():
                try:
                    final = final_dir(session_path, manifest)
                except (ValueError, PermissionError):
                    return pending
                if final.exists() and shard_identity(final) == manifest.episode_id:
                    raise AlreadyPublished(
                        "the take is already in its final place and is never deleted by discard"
                    )
            return pending
        final = final_dir(session_path, manifest)
        if final.exists() and manifest.storage_phase != "DISCARDED":
            raise AlreadyPublished("the take is already in its final place and is never deleted by discard")
        return None

    def remove(self, session_path: Path, manifest: EpisodeManifest) -> None:
        """Delete this take's container, preserving its ownership marker until all contents are gone."""
        pending = self.discardable_pending(session_path, manifest)
        if pending is None:
            return
        # Keep identity last so an interrupted removal remains provably owned and retryable.
        for child in sorted(pending.iterdir(), key=lambda child: child.name == IDENTITY_FILE):
            self._owned_container(pending, manifest)
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        pending.rmdir()
        fsync_dir(session_path)
