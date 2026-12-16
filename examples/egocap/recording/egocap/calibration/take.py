# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A recorded calibration take: one episode directory, read and never changed.

An episode holds, per camera, ``<camera>.mp4`` and a Zarr group of the same name with one ``capture_time``
row per frame; frame ``i`` of the video is row ``i``. Head and controller poses are rows of the tracking
group and glove joints rows of the glove group, each on its own times, so a pose at a frame's time is
interpolated with the rule the aligner uses for that field. Times are seconds; poses are 4x4, world from
body, in OpenXR axes.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zarr

from egocap.recording.alignment import FRAME_FIELD_RULES, interpolate_field
from egocap.recording.capture_measure import rows_without_pose

from .board import CalibrationError

#: The group holding head and controller poses, and the group holding glove joints.
TRACKING_SOURCE = "pico_controller"
GLOVE_SOURCE = "manus_glove"

#: Where an episode says what its tracking times are: the recorder's timing evidence, an attribute of the
#: episode, has an entry for each source, and that entry states the latency taken off the source's times, if
#: any was.
_TIMING_PATH = ("timing", "event_time", TRACKING_SOURCE)
_TAKEN_OFF_KEY = "latency_s"
#: The largest tracking latency believed: a station measures a few hundredths of a second.
MAX_TRACKING_LATENCY_S = 1.0

#: Frames worth decoding and discarding rather than seeking over: a seek restarts at a key frame, so over a
#: short gap it decodes more than walking does.
_SEEK_GAP_FRAMES = 48


#: What is said of an episode that stands there and may not be looked into: not that it is no episode, nor that
#: it recorded no camera.
_UNREADABLE = "the take could not be read"


class TakeError(CalibrationError):
    """A take that cannot be read as a recorded episode, or does not hold what was asked of it."""


class CalibrationTake:
    """Read-only view of one recorded episode, as the calibrations need it."""

    def __init__(self, episode_dir: Path | str) -> None:
        """Open the episode read-only; a directory that is not an episode is a ``TakeError``."""
        self._path = Path(episode_dir)
        try:
            self._group = zarr.open_group(str(self._path), mode="r")
        except PermissionError:
            raise TakeError(_UNREADABLE) from None
        except (OSError, ValueError):
            raise TakeError("the take could not be opened: it is not a recorded episode") from None
        # Listed from the videos: walking the Zarr hierarchy would warn about every video beside it.
        try:
            names = os.listdir(self._path)
        except OSError:
            # A directory that may be entered and not listed opens, and would read as one without a camera.
            raise TakeError(_UNREADABLE) from None
        # A recorder never writes a link, so a video that is one is no camera of the take: followed, it would
        # show whatever it leads to, from outside the recording too.
        videos = sorted(
            Path(name).stem
            for name in names
            if name.endswith(".mp4")
            and os.path.isfile(self._path / name)
            and not os.path.islink(self._path / name)
        )
        self._cameras = tuple(camera for camera in videos if self._array(camera, "capture_time") is not None)

    def _array(self, source: str, field: str) -> zarr.Array | None:
        """One field of a source, or None when the episode has no such source or field."""
        group = self._group.get(source)
        member = group.get(field) if isinstance(group, zarr.Group) else None
        return member if isinstance(member, zarr.Array) else None

    def _require_camera(self, camera: str) -> None:
        """Refuse a camera this take did not record."""
        if camera not in self._cameras:
            raise TakeError(f"camera {camera!r} is not in this take")

    def cameras(self) -> list[str]:
        """Names of the cameras that have both a video and frame times, sorted."""
        return list(self._cameras)

    def frame_count(self, camera: str) -> int:
        """Frames recorded for a camera: the rows of its time array."""
        self._require_camera(camera)
        return int(self._array(camera, "capture_time").shape[0])

    def _open_video(self, camera: str) -> cv2.VideoCapture:
        """A decoder on a camera's video; the caller releases it."""
        self._require_camera(camera)
        capture = cv2.VideoCapture(str(self._path / f"{camera}.mp4"))
        if not capture.isOpened():
            capture.release()
            raise TakeError(f"{camera}.mp4 could not be opened")
        return capture

    def image_size(self, camera: str) -> tuple[int, int]:
        """A camera's frame size as (width, height), from its video."""
        capture = self._open_video(camera)
        try:
            return int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()

    def tracking_latency_s(self) -> float | None:
        """The latency the recorder took off this take's head and controller times, in seconds: zero when it
        took none off. None when the take does not say what those times are, as one from another recorder
        does not.

        A camera's lag is measured against these times, so a lag solved from one take holds for another only
        as far as the two were recorded under the same latency.
        """
        entry: Any = dict(self._group.attrs)
        # The attributes are JSON a hand can have edited, so each level is looked into only while it is an
        # object.
        for key in _TIMING_PATH:
            entry = entry.get(key) if isinstance(entry, Mapping) else None
        if not isinstance(entry, Mapping):
            return None
        # A source with no latency configured states none: its times are the host's poll times as they were.
        if _TAKEN_OFF_KEY not in entry:
            return 0.0
        stated = entry[_TAKEN_OFF_KEY]
        # A bool is not a number. The range also rejects NaN and the infinities, which compare false, and
        # whole numbers no float can hold.
        believed = type(stated) in (int, float) and 0.0 <= stated <= MAX_TRACKING_LATENCY_S
        return float(stated) if believed else None

    def camera_time_span(self, camera: str) -> tuple[float, float] | None:
        """When a camera's first and last frame were captured, as recorded; None for a camera without a frame.

        Only the two ends are read. Whoever wants a take's length alone asks here: the rows between them
        are as many as the take's files claim, and reading them all is what ``camera_times`` is for.
        """
        self._require_camera(camera)
        times = self._array(camera, "capture_time")
        if times.shape[0] == 0:
            return None
        return float(times[0]), float(times[-1])

    def camera_times(self, camera: str, latency_s: float = 0.0) -> np.ndarray:
        """When each frame was exposed: its recorded capture time less the camera's latency."""
        self._require_camera(camera)
        return np.asarray(self._array(camera, "capture_time")[:], dtype=np.float64) - latency_s

    def frames(self, camera: str, indices: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(index, BGR frame)`` for ascending frame indices, decoding the video once, front to back."""
        total = self.frame_count(camera)
        capture = self._open_video(camera)
        try:
            position = 0
            for index in indices:
                index = int(index)
                # The decoder only moves forward; an index behind it would silently return a later frame.
                if not position <= index < total:
                    raise ValueError(f"frame indices must ascend within 0..{total - 1}")
                # A long gap is sought across; the frames after a seek are still decoded in order.
                if index - position > _SEEK_GAP_FRAMES:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    position = index
                # Grabbing advances the decoder without converting the skipped frames to images.
                while position < index:
                    if not capture.grab():
                        raise TakeError(f"{camera}.mp4 ends before frame {index}; the take is damaged")
                    position += 1
                decoded, frame = capture.read()
                if not decoded:
                    raise TakeError(f"{camera}.mp4 ends before frame {index}; the take is damaged")
                position = index + 1
                yield index, frame
        finally:
            capture.release()

    def _samples(
        self, source: str, fields: tuple[str, ...], posed_only: bool = False
    ) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
        """A source's rows in time order, one per distinct time; None when too few remain to interpolate.

        ``posed_only`` also leaves out a row in which a field holds no pose at all.
        """
        arrays = [self._array(source, name) for name in ("capture_time", *fields)]
        # Checked before loading: a recording without the source, or with a single row, has nothing to read.
        if any(array is None for array in arrays) or arrays[0].shape[0] < 2:
            return None
        times = np.asarray(arrays[0][:], dtype=np.float64)
        values = {name: np.asarray(array[:], dtype=np.float64) for name, array in zip(fields, arrays[1:])}
        # A row with a hole in it would poison every pose interpolated next to it.
        usable = np.isfinite(times)
        for value in values.values():
            usable &= np.isfinite(value).reshape(len(times), -1).all(axis=1)
            # A row kept while the body was untracked is all zero: no row of that body, as far as a pose goes.
            if posed_only:
                usable &= ~rows_without_pose(value)
        # The interpolators need strictly increasing times; unique sorts and keeps one row per time.
        times, first = np.unique(times[usable], return_index=True)
        # Two distinct times are the least an interpolator can span.
        if times.size < 2:
            return None
        rows = np.flatnonzero(usable)[first]
        return times, {name: value[rows] for name, value in values.items()}

    def _poses_at(
        self,
        source: str,
        frame_type: str,
        fields: dict[str, str],
        row_shape: tuple[int, ...],
        times: np.ndarray,
        max_gap_s: float | None,
        posed_only: bool = False,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Fields of a source interpolated at ``times`` as ``{key: values}``, and which times they hold for.

        ``fields`` maps each output key to its field name, and ``frame_type`` names the aligner's rules for
        them. A time outside the source's samples, or inside a gap in them longer than ``max_gap_s``, is
        invalid and its values are identity transforms of ``row_shape``. With ``posed_only`` a row in which
        a field holds no pose is not a sample, so a run of such rows is a gap like any other.
        """
        targets = np.asarray(times, dtype=np.float64).reshape(-1)
        valid = np.zeros(len(targets), dtype=bool)
        samples = self._samples(source, tuple(fields.values()), posed_only)
        # With nothing to interpolate, no time is valid; the stored row shape is unknown, so the usual one.
        if samples is None:
            return {key: np.broadcast_to(np.eye(4), (len(targets), *row_shape)).copy() for key in fields}, valid
        sample_times, values = samples
        # The interpolators raise outside the sampled range, so those times are masked, not passed.
        valid = np.isfinite(targets) & (targets >= sample_times[0]) & (targets <= sample_times[-1])
        if max_gap_s is not None:
            inside = np.flatnonzero(valid)
            # A time exactly on a sample has that sample on both sides, so it is never inside a gap.
            before = np.searchsorted(sample_times, targets[inside], side="right") - 1
            after = np.searchsorted(sample_times, targets[inside], side="left")
            valid[inside] = sample_times[after] - sample_times[before] <= max_gap_s
        out = {}
        for key, name in fields.items():
            # Shaped from the stored rows, so a recording with another joint count still reads.
            out[key] = np.broadcast_to(np.eye(4), (len(targets), *values[name].shape[1:])).copy()
            # The interpolators are not asked for an empty set of times.
            if valid.any():
                rule = FRAME_FIELD_RULES[frame_type][name]
                out[key][valid] = interpolate_field(rule, sample_times, values[name], targets[valid])
        return out, valid

    def head_poses_at(self, times: np.ndarray, *, max_gap_s: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The head pose at each time, shape (M, 4, 4), and a mask of the times it is known for.

        Position is interpolated linearly and rotation by slerp, as the aligner does. A time outside the
        recorded tracking is marked invalid rather than extrapolated, as is one inside a tracking gap longer
        than ``max_gap_s`` when that is given. Invalid rows hold the identity.
        """
        fields = {"head": "head_pose"}
        poses, valid = self._poses_at(TRACKING_SOURCE, "PicoTrackingFrame", fields, (4, 4), times, max_gap_s)
        return poses["head"], valid

    def controller_poses_at(
        self, times: np.ndarray, *, max_gap_s: float | None = None
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Both controllers' poses at each time as ``{"left", "right"}`` of (M, 4, 4), and the validity mask."""
        fields = {"left": "left_pose", "right": "right_pose"}
        return self._poses_at(TRACKING_SOURCE, "PicoTrackingFrame", fields, (4, 4), times, max_gap_s)

    def each_hand_poses_at(
        self, times: np.ndarray, *, max_gap_s: float | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Each glove's joint transforms at each time as ``{"left", "right"}`` of (M, 25, 4, 4), and a mask
        of its own for each hand.

        Joints are interpolated element by element, as the aligner does for glove frames. A glove row can
        hold a pose for one hand and none for the other, whose wrist was untracked: such a row is a hole in
        that hand alone, never a pose to interpolate from.
        """
        poses, known = {}, {}
        for side in ("left", "right"):
            fields = {side: f"{side}_hand_pose"}
            hand, known[side] = self._poses_at(
                GLOVE_SOURCE, "ManusFrame", fields, (25, 4, 4), times, max_gap_s, True
            )
            poses[side] = hand[side]
        return poses, known

    def hand_poses_at(
        self, times: np.ndarray, *, max_gap_s: float | None = None
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Both gloves' joint transforms at each time as ``{"left", "right"}`` of (M, 25, 4, 4), and the mask
        of the times both hands are known for.

        Read as ``each_hand_poses_at`` reads them. An episode with no glove rows gives an all-invalid mask.
        """
        poses, known = self.each_hand_poses_at(times, max_gap_s=max_gap_s)
        return poses, known["left"] & known["right"]
