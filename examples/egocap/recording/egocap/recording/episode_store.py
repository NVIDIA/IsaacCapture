# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Append-only on-disk episode storage: Zarr v3 numeric groups plus real MP4 video.

This is the concrete persistence backend used by the recording service. It writes
the same layout the recorders produce (one Zarr group per source holding one array
per field plus ``capture_time``/``receive_time``/``source_sequence``, and one ``<source>.mp4`` per
camera), but accepts each sample exactly once through :meth:`EpisodeStore.append_numeric`
and :meth:`EpisodeStore.append_video` instead of polling a clocked source buffer, so
nothing is resampled or dropped.

This module imports ``create_video_writer`` and ``resolve_video_encoder_options`` from this
package's own local ``video_writer_backends`` (``episode_layout`` imports only ``PENDING_SUFFIX``
from this package's own local ``constants``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

from .episode_layout import fsync_tree, naming_the_file
from .video_writer_backends import create_video_writer, resolve_video_encoder_options

logger = logging.getLogger(__name__)

#: Per-source timestamp arrays every group carries (seconds, float64).
TIMESTAMP_FIELDS = ("capture_time", "receive_time")
#: Source-assigned sequence number of each row (int64), the producer's own count so a missing, repeated or
#: reordered sample can be found offline. ``UNKNOWN_SEQUENCE`` marks a row whose producer gave none.
SEQUENCE_FIELD = "source_sequence"
UNKNOWN_SEQUENCE = -1
#: Every per-row array a group carries besides its declared fields.
ROW_FIELDS = (*TIMESTAMP_FIELDS, SEQUENCE_FIELD)
#: Rows buffered in memory per array before they are appended to disk.
FLUSH_ROWS = 256


@dataclass(frozen=True)
class FieldSpec:
    """One numeric field of a source: a name, numpy dtype string and per-row shape."""

    name: str
    dtype: str
    shape: tuple[int, ...] = ()


@dataclass(frozen=True)
class NumericSourceSpec:
    """A numeric source (pose tracker, glove, ...) and the fields recorded per row.

    ``frame_type`` names the frame definition that says how each field is resampled when the episode is time
    aligned (see ``alignment.FRAME_FIELD_RULES``); None leaves the session's default numeric frame type.
    """

    name: str
    fields: tuple[FieldSpec, ...]
    frame_type: str | None = None


@dataclass(frozen=True)
class VideoSourceSpec:
    """A camera: frame geometry, nominal playback fps, encoder and optional per-frame intrinsics."""

    name: str
    width: int
    height: int
    fps: float
    encoder: str = "ffmpeg_h264"
    intrinsics: bool = True
    encoder_options: dict[str, Any] | None = None


def validate_source_specs(numeric: tuple[NumericSourceSpec, ...], video: tuple[VideoSourceSpec, ...]) -> None:
    """Raise ValueError, naming the offending source, for a schema the store could not write.

    Checked up front so a configuration typo fails before any episode is started instead of leaving a retained
    take that has to be discarded on every attempt: field names must be unique, safe array names that do not
    collide with the timestamp arrays; dtypes must be numeric or bool; shapes non-negative; and each camera's
    encoder options must be valid for its encoder.
    """
    for spec in numeric:
        names = [f.name for f in spec.fields]
        if len(set(names)) != len(names):
            raise ValueError(f"{spec.name}: duplicate field names {names}")
        for field in spec.fields:
            if not field.name or "/" in field.name or "\\" in field.name or field.name.startswith("."):
                raise ValueError(f"{spec.name}: field name {field.name!r} is not a safe array name")
            if field.name in ROW_FIELDS:
                raise ValueError(
                    f"{spec.name}: field name {field.name!r} collides with a per-row timestamp or sequence array"
                )
            try:
                kind = np.dtype(field.dtype).kind
            except TypeError as exc:
                raise ValueError(f"{spec.name}/{field.name}: invalid dtype {field.dtype!r}") from exc
            if kind not in "biuf":
                raise ValueError(f"{spec.name}/{field.name}: dtype {field.dtype!r} must be bool, integer or float")
            if any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in field.shape):
                raise ValueError(f"{spec.name}/{field.name}: invalid shape {field.shape!r}")
    for vspec in video:
        resolve_video_encoder_options(vspec.encoder, vspec.encoder_options)  # ValueError on bad keys or values


class _SourceArrays:
    """Buffered, append-only Zarr arrays for one source group."""

    def __init__(self, group: zarr.Group, fields: tuple[FieldSpec, ...], directory: Path) -> None:
        """Create one empty, row-appendable Zarr array per field inside ``group``, which is ``directory``."""
        self.rows = 0
        self._directory = directory
        self._buffers: dict[str, list[np.ndarray]] = {}
        self._arrays: dict[str, zarr.Array] = {}
        for field in fields:
            self._arrays[field.name] = group.create_array(
                field.name,
                shape=(0, *field.shape),
                chunks=(FLUSH_ROWS, *field.shape),
                dtype=np.dtype(field.dtype),
                compressors=ZstdCodec(),
            )
            self._buffers[field.name] = []

    def prepare(self, row: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Validate and copy one complete row (declared fields, shapes and dtypes) without storing it."""
        if set(row) != set(self._arrays):
            raise ValueError(f"row fields {sorted(row)} != declared {sorted(self._arrays)}")
        converted = {}
        for name, array in self._arrays.items():
            value = np.asarray(row[name])
            if value.shape != array.shape[1:]:
                raise ValueError(f"field {name!r}: shape {value.shape} != declared {array.shape[1:]}")
            if value.dtype != array.dtype:
                raise ValueError(f"field {name!r}: dtype {value.dtype} != declared {array.dtype}")
            converted[name] = value.copy()
        return converted

    def commit(self, converted: dict[str, np.ndarray]) -> None:
        """Buffer a row returned by :meth:`prepare` and flush a full chunk to disk."""
        for name, value in converted.items():
            self._buffers[name].append(value)
        self.rows += 1
        if len(self._buffers[next(iter(self._buffers))]) >= FLUSH_ROWS:
            self.flush()

    def flush(self) -> None:
        """Append buffered rows to disk."""
        for name, buffered in self._buffers.items():
            if buffered:
                # The rows go into files of this source's own directory and nowhere else.
                with naming_the_file(self._directory / name):
                    self._arrays[name].append(np.stack(buffered), axis=0)
                buffered.clear()


class EpisodeStore:
    """Writes one pending episode directory; each accepted sample is stored exactly once."""

    def __init__(
        self,
        pending_dir: Path,
        numeric: tuple[NumericSourceSpec, ...],
        video: tuple[VideoSourceSpec, ...],
    ) -> None:
        """Create ``pending_dir`` (which must not exist) and every Zarr group; no encoder is started yet.

        Encoders are started separately by :meth:`start_encoders` so the caller already owns this store (and can
        abort it) when a later encoder fails to open; there is deliberately no construct-and-start shortcut.
        """
        names = [s.name for s in numeric] + [s.name for s in video]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate source names: {names}")
        self.pending_dir = Path(pending_dir)
        self.pending_dir.mkdir(parents=True, exist_ok=False)
        self._root = zarr.open_group(str(self.pending_dir), mode="w", zarr_format=3)
        self._numeric: dict[str, _SourceArrays] = {}
        self._video: dict[str, _SourceArrays] = {}
        self._writers: dict[str, Any] = {}
        self._video_specs = {s.name: s for s in video}
        self._sealed = False
        self._accepting = True
        self._encoders_started = False
        #: Effective encoder options per camera (empty for encoders without options), for provenance.
        self.encoder_options: dict[str, dict[str, Any]] = {}
        self._release_failures: dict[str, str] | None = None
        #: Whether :meth:`abandon` found every encoder gone; None until it is called. Once it was called the
        #: video is not complete whatever a release says, so the store can no longer be sealed.
        self._abandoned: bool | None = None
        timestamps = (*(FieldSpec(n, "float64") for n in TIMESTAMP_FIELDS), FieldSpec(SEQUENCE_FIELD, "int64"))
        for spec in numeric:
            self._numeric[spec.name] = _SourceArrays(
                self._root.create_group(spec.name), timestamps + spec.fields, self.pending_dir / spec.name
            )
        for vspec in video:
            extra = (FieldSpec("intrinsics", "float64", (3, 3)),) if vspec.intrinsics else ()
            self._video[vspec.name] = _SourceArrays(
                self._root.create_group(vspec.name), timestamps + extra, self.pending_dir / vspec.name
            )

    def start_encoders(self) -> None:
        """Start one real encoder per camera, in order.

        If a later camera fails, nothing of the take is to be kept: the encoders already started are stopped
        with :meth:`abandon`, not finished, and the primary failure is raised, saying so when one of them could
        not be stopped. The store stays valid for the caller to abandon again or to abort.
        """
        self._require_open()
        if self._encoders_started:
            raise RuntimeError("encoders were already started for this store")
        self._encoders_started = True
        try:
            for vspec in self._video_specs.values():
                source_config = {"video_encoder_options": vspec.encoder_options} if vspec.encoder_options else None
                self.encoder_options[vspec.name] = resolve_video_encoder_options(
                    vspec.encoder, vspec.encoder_options
                )
                self._writers[vspec.name] = create_video_writer(
                    vspec.encoder,
                    str(self.pending_dir / f"{vspec.name}.mp4"),
                    vspec.width,
                    vspec.height,
                    vspec.fps,
                    source_config=source_config,
                )
        except BaseException as exc:
            detail = "" if self.abandon() else "; an encoder that was already started could not be stopped"
            raise RuntimeError(f"video encoder startup failed: {exc}{detail}") from exc

    def _require_open(self) -> None:
        """Reject any append once sealing or aborting has begun."""
        if not self._accepting:
            raise RuntimeError("episode store is closed to new samples")

    def append_numeric(
        self,
        source: str,
        capture_time: float,
        receive_time: float,
        fields: Mapping[str, Any],
        source_sequence: int | None = None,
    ) -> None:
        """Store one numeric row: timestamps, the producer's sequence number if known, and the declared fields."""
        self._require_open()
        arrays = self._numeric[source]
        row = {
            "capture_time": capture_time,
            "receive_time": receive_time,
            SEQUENCE_FIELD: np.int64(UNKNOWN_SEQUENCE if source_sequence is None else source_sequence),
            **fields,
        }
        arrays.commit(arrays.prepare(row))

    def append_video(
        self,
        source: str,
        frame_bgr: np.ndarray,
        capture_time: float,
        receive_time: float,
        intrinsics: np.ndarray | None = None,
        source_sequence: int | None = None,
    ) -> None:
        """Store one camera frame (uint8 BGR) and its timestamp row; one encoded frame per call.

        The row is validated, then the frame is handed to the encoder, and only then is the row
        counted, so a rejected row or a failed encoder write never leaves a count without its frame.
        """
        self._require_open()
        spec = self._video_specs[source]
        row: dict[str, Any] = {
            "capture_time": capture_time,
            "receive_time": receive_time,
            SEQUENCE_FIELD: np.int64(UNKNOWN_SEQUENCE if source_sequence is None else source_sequence),
        }
        if spec.intrinsics:
            if intrinsics is None:
                raise ValueError(f"{source}: intrinsics are declared but missing")
            row["intrinsics"] = intrinsics
        elif intrinsics is not None:
            raise ValueError(f"{source}: intrinsics supplied but not declared")
        arrays = self._video[source]
        converted = arrays.prepare(row)
        self._writers[source].write(frame_bgr)
        arrays.commit(converted)

    def write_attributes(self, attributes: Mapping[str, Any]) -> None:
        """Set dataset-level attributes (task, identity, ...) on the episode root group."""
        self._require_open()
        self._root.attrs.update(dict(attributes))

    def counts(self) -> dict[str, int]:
        """Rows accepted so far per source (video: frames encoded)."""
        return {n: s.rows for n, s in {**self._numeric, **self._video}.items()}

    def _release_writers(self) -> dict[str, str]:
        """Release every encoder exactly once and remember each failure; later calls reuse the first outcome.

        An encoder that failed to release is never retried: upstream release is idempotent and a second
        call would wrongly look successful, so the failure stays recorded for seal and abort.
        """
        if self._release_failures is None:

            def release(writer: Any) -> str | None:
                """Finish one encoder; what it raised is returned, so one failure hides no other."""
                try:
                    writer.release()
                except Exception as exc:  # noqa: BLE001 - record every encoder failure, report them together
                    return str(exc)
                return None

            # A release waits for its encoder process to write out its file. The cameras' encoders are separate
            # processes, so they are waited for together: the wait is the slowest one's, not their sum.
            with ThreadPoolExecutor(
                max_workers=len(self._writers) or 1, thread_name_prefix="encoder-release"
            ) as pool:
                outcomes = list(pool.map(release, self._writers.values()))
            self._release_failures = {
                name: failure for name, failure in zip(self._writers, outcomes, strict=True) if failure is not None
            }
        return self._release_failures

    def seal(self) -> dict[str, int]:
        """Flush arrays, finish video, and fsync; returns counts only if every step really succeeded.

        A failure is permanent for this store: a later seal raises again and never reports success.
        """
        self._accepting = False
        if self._sealed:
            return self.counts()
        if self._abandoned is not None:
            raise RuntimeError("video encoding was abandoned: the encoders were stopped, not finished")
        for source in (*self._numeric.values(), *self._video.values()):
            source.flush()
        failures = self._release_writers()
        if failures:
            raise RuntimeError("video encoding failed: " + "; ".join(f"{n}: {e}" for n, e in failures.items()))
        # Payload durability must precede publishing a SEALED manifest.
        with naming_the_file(self.pending_dir):
            fsync_tree(self.pending_dir)
        self._sealed = True
        return self.counts()

    def abort(self) -> bool:
        """Finish the encoders of a take whose data is kept; True only if every one confirmed release.

        The pending directory is left on disk. When this returns False an encoder's release is unconfirmed:
        the video may be incomplete, and the caller must not report release. Nothing is forced here, because
        what the encoders wrote is still wanted. A caller that is removing the take's data, and only that
        caller, stops them with :meth:`abandon`; after it, this answers what that found.
        """
        self._accepting = False
        if self._abandoned is not None:
            return self._abandoned
        return not self._release_writers()

    def abandon(self) -> bool:
        """Stop every encoder with no regard for what it wrote; True only when nothing of any is left.

        For a take whose data is being removed, and for nothing else: a discard, and a take that failed to
        start. There an encoder holds nothing worth protecting, so one that has already ended, however it
        ended, is over, and one still running is asked to stop, terminated and killed in turn
        (``VideoWriterBackend.abandon``). A release that failed earlier does not stand in the way: it said the
        file may be incomplete, and the file is going. False when an encoder cannot be confirmed gone; the
        caller then keeps the data, and may call again.

        Never for a take that is kept or may be recovered. :meth:`seal` and :meth:`abort` finish those, a
        failure of theirs stands, and after this was called :meth:`seal` refuses for good.
        """
        self._accepting = False
        gone = True
        for name, writer in self._writers.items():
            try:
                stopped = writer.abandon()
            except Exception:  # noqa: BLE001 - one encoder that cannot be stopped must not hide the others
                logger.exception("stopping the encoder of %s failed", name)
                stopped = False
            gone = gone and stopped
        self._abandoned = gone
        return gone
