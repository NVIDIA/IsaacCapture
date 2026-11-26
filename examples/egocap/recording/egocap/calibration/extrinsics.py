# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where the head camera sits on the headset, by hand-eye calibration against the recorded head pose.

A board stands still while the operator looks at it from many places. Each view gives the board's pose in the
camera (from its corners) and the headset's pose in the world (from tracking). The camera-on-headset
transform sought is the one that puts the board at the same place in the world in every view, and how far
the board still wanders under it is the measure of the fit.

A still board is not yet a right answer: seen from a head that hardly turned, or turned about one axis only,
it stands still under many camera poses. Such views are refused, and the record says how well the views
kept pin the camera's position.

Nor is a head pose that arrives a head pose that is right. A headset that loses sight of the room goes on
reporting where it looks, with a position that no longer follows the head, and finds its place again with a
leap, often into another frame than it left. ``HeadTrackReader`` reads that from the track itself, so that
a caller can keep to the head poses of one stretch of sound tracking.

``T_a_b`` maps a point in frame ``b`` to frame ``a``. The headset frame here is forward-left-up.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .board import BoardSpec, BoardView, CalibrationError
from .camera_model import board_pose
from .files import OPENXR_POSES, POSE_SOURCE_KEY, Intrinsics
from .frames import R_OPENXR_FROM_FLU, homogeneous, invert_pose

#: Fewest views a hand-eye solve takes: two motions between them.
MIN_VIEWS = 3
#: A view is kept when the board it implies stands within this many times the views' median distance from
#: their median board position. Measured on 150 synthetic takes of 30 views with tracking right to a
#: millimeter, two of the views' head positions 4 cm off: a fixed limit of 5 cm kept those views, 127 takes
#: graded bad and 7 of the 23 that could be installed were over 10 mm off; three medians dropped them, and
#: all 150 graded excellent with none over 10 mm off. Of 150 sound takes 6 lost a view, none more than two.
_BOARD_SHIFT_MEDIANS = 3.0
#: ...a limit never under this, the wander the grade calls excellent, so that views which agree that well are
#: not told apart, and never over this, whatever the views' scatter...
MIN_BOARD_SHIFT_M = 0.005
MAX_BOARD_SHIFT_M = 0.05
#: ...and within this angle of the mean board orientation.
MAX_BOARD_TURN_DEG = 10.0
#: The head counts as having moved when its position varies at least this much along some axis...
MIN_HEAD_POSITION_STD_M = 0.03
#: ...or some rotation differs from the first by at least this Frobenius distance (about 20 degrees).
MIN_HEAD_ROTATION_FROBENIUS = 0.5
#: Least the head must turn over the views of the board, as a root-mean-square angle about the axis it turned
#: most about. Measured on 30 views at 1 mm / 0.1 degree of tracking noise: under 2 degrees about every axis
#: the solved position was 11 to 33 mm off (median of 40 takes each) with the board wandering under 3 mm.
MIN_HEAD_TURN_DEG = 2.0
#: ...and about the next axis. Measured the same way: a head turned 11 degrees one way and under 1 degree
#: about a second axis left the position 16 to 49 mm off, almost all of it along the axis it turned about.
MIN_HEAD_SECOND_TURN_DEG = 1.0
#: Share of the views, those that turned furthest off the main axis, left out of the turning information.
#: Measured: 4 views of a head turning about two axes among 24 of a still head left 27% of 200 takes over
#: 10 mm off; counting every view put 161 of them under the 10 mm limit, leaving out a tenth put 1.
_TURN_TRIM = 0.1
#: Turning information, in squared radians, below which the views say nothing about some direction.
_NO_TURN_INFORMATION = 1e-12

#: How many times stiller the board must stand with the head poses inverted for that reading to be kept.
_INVERSION_MARGIN = 2.0

# A headset reports a pose whether or not it still knows where it is. One that has lost its position goes on
# reporting where it looks, and a position carried by its turning alone: about a millimeter for each degree,
# where a tracked head's moves several times as far, by its own motion and by the jitter of tracking. When
# the position is found again it leaps there. The limits of the lost position are from measurements on a
# headset of this kind, in the measure they were taken in: the path of the position over the path of the
# turning, each summed over the poses as they were recorded. What a sound sweep reads on the pose stream
# these takes record is not measured yet, which is why a solve's record carries its take's readings.

#: The time over which a head track's position is set against its turning, in seconds, and the step from one
#: such window to the next.
TRACK_WINDOW_S = 2.0
_TRACK_WINDOW_STEP_S = 0.25
#: A position that follows the head's turning by less than this over a window, in meters per degree, is lost.
TRACK_FROZEN_M_PER_DEG = 0.002
#: Least the head must turn in a window, in degrees, for the window to say anything of the position.
TRACK_MIN_TURN_DEG = 4.0
#: A step from one pose to the next that takes longer than this, in seconds, is a hole in the track: what
#: the head did in it is not known, and it counts for neither path.
_TRACK_GAP_S = 0.25
#: A step in a head's position is a jump from this size, in meters...
HEAD_JUMP_M = 0.01
#: ...when it is this many times what the head moved in the same time just before it and just after it. A
#: head that speeds up has moved as far after as during, and one that jerks out and back has not moved.
_JUMP_FACTOR = 3.0
#: The time a jump is looked for in, in seconds: longer than the step between two tracking samples. And the
#: shares of it that one is looked for in as well: a head moving fast hides a small leap in the whole time,
#: and poses that come slowly spread a leap beyond the shorter one.
_JUMP_S = 0.04
_JUMP_SHARES = (1.0, 0.5)
#: Step between the moments a jump is looked for at, in seconds.
_JUMP_STEP_S = 0.01
#: For how long after a jump, or after a position was found again, the position is not yet used, in seconds.
_SETTLE_S = 0.2
#: Stretches of a track whose jumps add up to within this of each other, in meters, are in one frame.
_SAME_FRAME_M = 0.005

#: Spacing of the camera lags tried by a latency search.
LATENCY_STEP_S = 0.01
#: Lags whose board spread is within this factor of the smallest are not told apart by the data.
_LATENCY_TIE_RATIO = 1.1
#: A lag other than the given one is adopted only when it cuts the board spread by this share and this much.
_LATENCY_MIN_GAIN_RATIO = 0.2
_LATENCY_MIN_GAIN_M = 0.001

#: OpenCV's hand-eye solvers, all of which are run and compared.
_SOLVERS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}
_T_OPENXR_FROM_FLU = homogeneous(R_OPENXR_FROM_FLU, np.zeros(3))

_FRAME_CONVENTION = (
    "T_headset_camera maps a point in the camera's optical frame (X right, Y down, Z along the view) into "
    "the headset frame with X forward, Y left and Z up, in meters. T_headset_camera_openxr is the same camera "
    "pose with the headset in OpenXR axes (X right, Y up, Z backward)."
)


class ViewsDisagreeError(CalibrationError):
    """Too few views of the board agree on where it stands for a solve.

    A board that was moved does that, and so do head poses that are wrong. The solve cannot tell which, and
    says the first; a caller that knows the head tracking failed can say the second.
    """


def head_motion_problem(head_poses: np.ndarray) -> str | None:
    """Why these head poses cannot carry a hand-eye solve, for the operator; None when the head moved enough.

    The head barely moved when its position varies less than ``MIN_HEAD_POSITION_STD_M`` along every axis and
    no rotation is further than ``MIN_HEAD_ROTATION_FROBENIUS`` from the first: a headset left on a table, or
    tracking that froze.
    """
    poses = np.asarray(head_poses, dtype=np.float64).reshape(-1, 4, 4)
    # A single pose shows no motion at all.
    if len(poses) > 1:
        position_std = float(poses[:, :3, 3].std(axis=0).max())
        rotation_change = float(np.linalg.norm(poses[:, :3, :3] - poses[0, :3, :3], axis=(1, 2)).max())
        if position_std >= MIN_HEAD_POSITION_STD_M or rotation_change >= MIN_HEAD_ROTATION_FROBENIUS:
            return None
    return (
        "The headset hardly moved during the take, so the camera's place on it cannot be solved. Record again "
        "while moving and turning your head around the board. If you did move, check the headset was tracked."
    )


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Each run of true values in a mask, as its first index and the index past its last."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]]).astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _steps(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far the position moves, in meters, and how far the head turns, in degrees, from each pose of a
    track to the next."""
    # One pose, or none, has no step.
    if len(poses) < 2:
        return np.zeros(0), np.zeros(0)
    turns = Rotation.from_matrix(poses[:, :3, :3])
    turned = np.degrees((turns[:-1].inv() * turns[1:]).magnitude())
    return np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1), turned


def head_motion_per_degree(
    times_s: np.ndarray, head_poses: np.ndarray, *, longest_step_s: float = _TRACK_GAP_S
) -> float | None:
    """How far a head track's position moves for each degree the head turns, in meters per degree: the
    length of the position's path over the length of the turning's, each summed from pose to pose over the
    samples given. None when the head turned under ``TRACK_MIN_TURN_DEG`` in all.

    The figure is one of the track as it was recorded: taken over fewer poses it loses the jitter of
    tracking, which is part of what a tracked position's path is made of. A step longer than
    ``longest_step_s`` is a hole in the track and counts for neither path.
    """
    times = np.asarray(times_s, dtype=np.float64).reshape(-1)
    moved, turned = _steps(np.asarray(head_poses, dtype=np.float64).reshape(-1, 4, 4))
    counted = np.diff(times) <= longest_step_s
    turning = float(turned[counted].sum())
    return float(moved[counted].sum()) / turning if turning >= TRACK_MIN_TURN_DEG else None


class HeadTrackReader:
    """Reads a head track as its poses arrive: where the position was lost, where it leapt, and from those
    which stretch of sound tracking a moment belongs to.

    The position is lost over a window of ``TRACK_WINDOW_S`` in which the head turned ``TRACK_MIN_TURN_DEG``
    and the position followed by less than ``lost_below_m_per_deg`` (``head_motion_per_degree``). A leap is
    a step of ``HEAD_JUMP_M`` that the motion around it does not account for. Windows and leaps are looked
    for at moments fixed on the track's own clock, each once, so that a track read as it arrives and one
    read whole are read alike; only the poses still needed for that are held.
    """

    def __init__(
        self, *, lost_below_m_per_deg: float = TRACK_FROZEN_M_PER_DEG, longest_step_s: float = _TRACK_GAP_S
    ) -> None:
        """Start reading a track. The limits are those of a track given as densely as it was recorded; a
        caller with fewer poses passes limits that hold for those."""
        self._limit = lost_below_m_per_deg
        self._longest_step_s = longest_step_s
        # The poses still to be read from.
        self._times = np.zeros(0)
        self._poses = np.zeros((0, 4, 4))
        # What was found: the spans the position was lost over, the leaps, and each turning window's figure.
        self._lost: list[list[float]] = []
        self._jumps: list[tuple[float, np.ndarray]] = []
        self._readings: list[float] = []
        # Where the reading stands: the number of the next moment a leap is looked for at and of the next
        # window, the leap being found (where it began, its size, time and vector so far), and the time up
        # to which leaps are known.
        self._moment: int | None = None
        self._window: int | None = None
        self._run: tuple[float, float, float, np.ndarray] | None = None
        self._settled_s = -math.inf

    @property
    def readings(self) -> np.ndarray:
        """The figure of every window read so far in which the head turned enough, in meters per degree."""
        return np.asarray(self._readings)

    @property
    def lost_spans(self) -> list[tuple[float, float]]:
        """The spans of time the position was lost over, in order, each as its first and last moment."""
        return [(start, end) for start, end in self._lost]

    @property
    def unusable_spans(self) -> list[tuple[float, float]]:
        """Every span of time whose position cannot be used, in order: those the position was lost over
        and the leaps, each with the ``_SETTLE_S`` after it, and one span where they run into each other."""
        spans = [(start, end + _SETTLE_S) for start, end in self._lost]
        spans += [(at - 0.5 * _JUMP_S, at + 0.5 * _JUMP_S + _SETTLE_S) for at, _ in self._jumps]
        merged: list[tuple[float, float]] = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def add(self, times_s: np.ndarray, head_poses: np.ndarray) -> None:
        """Take in the poses (world from head) that arrived, in time order. One that is not later than the
        last pose taken in is left out: the paths are summed in the order of time."""
        times = np.asarray(times_s, dtype=np.float64).reshape(-1)
        poses = np.asarray(head_poses, dtype=np.float64).reshape(-1, 4, 4)
        latest = self._times[-1] if len(self._times) else -math.inf
        later = times > np.maximum.accumulate(np.concatenate([[latest], times]))[:-1]
        self._times = np.concatenate([self._times, times[later]])
        self._poses = np.concatenate([self._poses, poses[later]])
        # Without a pose there is no clock to place a moment on.
        if not len(self._times):
            return
        self._find_jumps()
        self._read_windows()
        # Held from here on: the next window, the next moment's reach back, and the window up to now.
        first_moment = self._moment * _JUMP_STEP_S - 1.5 * _JUMP_S
        needed = min(self._window * _TRACK_WINDOW_STEP_S, first_moment, self._times[-1] - TRACK_WINDOW_S)
        # One pose before that stays, for what is interpolated between it and the next.
        first = max(int(np.searchsorted(self._times, needed, side="right")) - 1, 0)
        self._times, self._poses = self._times[first:], self._poses[first:]

    def _find_jumps(self) -> None:
        """Look for a leap at each moment the poses now reach far enough past."""
        # A leap is not looked for within its reach of the track's start, where what came before is not known.
        if self._moment is None:
            self._moment = math.ceil((self._times[0] + 1.5 * _JUMP_S) / _JUMP_STEP_S)
        last = math.floor((self._times[-1] - 1.5 * _JUMP_S) / _JUMP_STEP_S)
        if last < self._moment:
            return
        moments = np.arange(self._moment, last + 1) * _JUMP_STEP_S
        positions = self._poses[:, :3, 3]

        def moved(start_s: float, span_s: float) -> np.ndarray:
            """How far the position goes in ``span_s`` from ``start_s`` after each moment."""
            at = [
                np.column_stack(
                    [np.interp(moments + offset, self._times, positions[:, axis]) for axis in range(3)]
                )
                for offset in (start_s, start_s + span_s)
            ]
            return at[1] - at[0]

        found = np.zeros(len(moments), dtype=bool)
        size, leap = np.zeros(len(moments)), np.zeros((len(moments), 3))
        for span in (share * _JUMP_S for share in _JUMP_SHARES):
            before, across, after = moved(-1.5 * span, span), moved(-0.5 * span, span), moved(0.5 * span, span)
            step = np.linalg.norm(across, axis=1)
            around = np.maximum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
            seen = (step >= HEAD_JUMP_M) & (step >= _JUMP_FACTOR * around)
            # Seen over both times, a leap is as large as the larger sight of it.
            larger = seen & (step > size)
            size[larger], leap[larger] = step[larger], (across - 0.5 * (before + after))[larger]
            found |= seen
        # A leap being found when the poses last ran out has ended if the first new moment does not find it.
        if self._run is not None and not found[0]:
            self._jumps.append((self._run[2], self._run[3]))
            self._run = None
        for first, past in _runs(found):
            # One leap is found from every moment near it; the one it is largest from sits on it.
            on = first + int(np.argmax(size[first:past]))
            best = (float(size[on]), float(moments[on]), leap[on])
            began = float(moments[first])
            if self._run is not None:
                began = self._run[0]
                best = max((self._run[1:], best), key=lambda leap: leap[0])
            # A run that reaches the last moment may go on in the poses still to come.
            if past == len(found):
                self._run = (began, *best)
            else:
                self._jumps.append(best[1:])
                self._run = None
        self._moment = last + 1
        # Leaps are looked for up to the last moment, or to where one still being found began. One found
        # later takes the steps half its time before it out of the paths, so those are not settled yet.
        looked_to = float(moments[-1]) if self._run is None else self._run[0] - _JUMP_STEP_S
        self._settled_s = looked_to - 0.5 * _JUMP_S

    def _counted_steps(self) -> tuple[np.ndarray, np.ndarray]:
        """The steps of the poses held, as ``_steps`` gives them, with nothing for a step that is a hole in
        the track or a leap: neither is the head's own motion."""
        moved, turned = _steps(self._poses)
        counted = np.diff(self._times) <= self._longest_step_s
        for at, _ in self._jumps:
            counted &= (self._times[1:] < at - 0.5 * _JUMP_S) | (self._times[:-1] > at + 0.5 * _JUMP_S)
        return np.where(counted, moved, 0.0), np.where(counted, turned, 0.0)

    def _read_windows(self) -> None:
        """Read each window that the leaps are now known for to its end."""
        # The first window is the first to begin with a pose in hand.
        if self._window is None:
            self._window = math.ceil(self._times[0] / _TRACK_WINDOW_STEP_S)
        # None is read before the leaps are known to the end of the next one.
        if self._settled_s < self._window * _TRACK_WINDOW_STEP_S + TRACK_WINDOW_S:
            return
        last = math.floor((self._settled_s - TRACK_WINDOW_S) / _TRACK_WINDOW_STEP_S)
        starts = np.arange(self._window, last + 1) * _TRACK_WINDOW_STEP_S
        moved, turned = (np.concatenate([[0.0], np.cumsum(steps)]) for steps in self._counted_steps())
        # The poses of each window, and the steps between them.
        first = np.searchsorted(self._times, starts, side="left")
        end = np.maximum(np.searchsorted(self._times, starts + TRACK_WINDOW_S, side="left") - 1, first)
        path, turning = moved[end] - moved[first], turned[end] - turned[first]
        told = turning >= TRACK_MIN_TURN_DEG
        self._readings.extend((path[told] / turning[told]).tolist())
        for window in np.flatnonzero(told & (path < self._limit * turning)).tolist():
            # A window reads as lost once most of it is, so the loss may reach a step beyond it either way.
            span = [
                float(self._times[first[window]]) - _TRACK_WINDOW_STEP_S,
                float(self._times[end[window]]) + _TRACK_WINDOW_STEP_S,
            ]
            # Windows overlap, so a loss is found in several: one span holds them.
            if self._lost and span[0] <= self._lost[-1][1]:
                self._lost[-1][1] = max(self._lost[-1][1], span[1])
            else:
                self._lost.append(span)
        self._window = max(self._window, last + 1)

    def reading(self) -> float | None:
        """The figure of the last ``TRACK_WINDOW_S`` up to the newest pose, in meters per degree; None when
        the head turned too little in them to say anything."""
        moved, turned = self._counted_steps()
        lately = (
            self._times[:-1] >= self._times[-1] - TRACK_WINDOW_S if len(self._times) else np.zeros(0, dtype=bool)
        )
        turning = float(turned[lately].sum())
        return float(moved[lately].sum()) / turning if turning >= TRACK_MIN_TURN_DEG else None

    def _frames(self) -> list[int]:
        """The stretch that follows each leap, in the order of the leaps.

        A leap in tracked motion moves the frame by the leap, so what follows belongs with an earlier
        stretch where the leaps since undo each other, as when a position leaps away and back. A leap made
        while the position was lost, or as it was found again, begins a frame nothing ties to any before.
        """
        frames: list[tuple[int, np.ndarray]] = [(0, np.zeros(3))]
        epoch, shift = 0, np.zeros(3)
        following = []
        for at, vector in self._jumps:
            if any(start - _SETTLE_S <= at <= end + _SETTLE_S for start, end in self._lost):
                epoch, shift = epoch + 1, np.zeros(3)
            else:
                shift = shift + vector
            same = [
                label
                for label, (begun, moved) in enumerate(frames)
                if begun == epoch and np.linalg.norm(moved - shift) <= _SAME_FRAME_M
            ]
            if not same:
                frames.append((epoch, shift))
            following.append(same[0] if same else len(frames) - 1)
        return following

    @property
    def stretch_count(self) -> int:
        """How many stretches of sound tracking the track has been split into so far: one, while no leap
        has begun another."""
        return max([0, *self._frames()]) + 1

    def stretches(self, times_s: np.ndarray) -> np.ndarray:
        """Which stretch of sound tracking each time belongs to: 0, 1, 2 and so on in the order they begin,
        and -1 for a time whose position cannot be used: one in a span the position was lost over, in a
        leap, or within ``_SETTLE_S`` after either. A lost span by itself splits nothing: what lies before
        and after it is one stretch unless the position leapt.

        A time the track has not been read up to yet is taken for sound.
        """
        times = np.asarray(times_s, dtype=np.float64).reshape(-1)
        # How many leaps lie before each time says which stretch it is in.
        leaps = np.asarray([at for at, _ in self._jumps])
        labels = np.asarray([0, *self._frames()])[np.searchsorted(leaps, times, side="left")]
        for start, end in self.unusable_spans:
            labels[(times >= start) & (times <= end)] = -1
        return labels


def head_track_stretches(times_s: np.ndarray, head_poses: np.ndarray) -> np.ndarray:
    """Which stretch of sound position tracking each sample of a head track belongs to: 0, 1, 2 and so on in
    the order they begin, and -1 for a sample whose position cannot be used (``HeadTrackReader.stretches``).

    ``head_poses`` are the head's poses (world from head) at ``times_s``, in time order, as densely as they
    were recorded. Head poses of one stretch can be solved from together; those of two cannot.
    """
    reader = HeadTrackReader()
    reader.add(times_s, head_poses)
    return reader.stretches(times_s)


def _turn_vectors(head_poses: np.ndarray) -> np.ndarray:
    """Each head pose's turn away from the poses' mean orientation, as a rotation vector in radians, centred."""
    rotations = Rotation.from_matrix(head_poses[:, :3, :3])
    vectors = (rotations.mean().inv() * rotations).as_rotvec()
    return vectors - vectors.mean(axis=0)


def head_turn_spread_deg(head_poses: np.ndarray) -> np.ndarray:
    """How far three or more head poses turn from their mean orientation: the root-mean-square angle in
    degrees about the axis they turn most about, about the next, and about the last.

    A hand-eye solve finds the camera's offset along an axis only from turns about the other two, so the
    second figure is what a head that only turned one way lacks.
    """
    poses = np.asarray(head_poses, dtype=np.float64).reshape(-1, 4, 4)
    return np.degrees(np.linalg.svd(_turn_vectors(poses), compute_uv=False) / np.sqrt(len(poses)))


def head_turn_problem(head_poses: np.ndarray) -> str | None:
    """Why the head poses at the views of the board cannot carry a hand-eye solve, for the operator; None
    when the head turned enough, and about more than one axis.

    Unlike ``head_motion_problem`` this judges turning alone, since moving without turning fixes nothing,
    and only the poses it is given: the views a solve is about to use, not the whole take.
    """
    most, second, _ = head_turn_spread_deg(head_poses)
    # Asked first: a head that hardly turned is not to be told it turned about one axis only.
    if most < MIN_HEAD_TURN_DEG:
        return (
            "The headset hardly turned while the board was in view, so the camera's place on it cannot be "
            "solved. Record again, turning your head in every direction while you look at the board."
        )
    # However far the head turned about one axis, the camera's offset along that axis stays free.
    if second < MIN_HEAD_SECOND_TURN_DEG:
        return (
            "The headset turned about one axis only while the board was in view, which leaves the camera's "
            "place along that axis unsolved. Record again, nodding and tilting your head as well as turning it."
        )
    return None


def _require_turns(head_poses: np.ndarray) -> None:
    """Refuse, in the operator's words, head poses that cannot carry a hand-eye solve."""
    problem = head_turn_problem(head_poses)
    if problem is not None:
        raise CalibrationError(problem)


def position_uncertainty_m(spread_m: float, head_poses: np.ndarray) -> float | None:
    """How far off a solved camera position may be along the direction its views pin least, in meters; None
    when they do not pin that direction at all.

    Turns about an axis say nothing of the camera's offset along it, so the offset along the axis the head
    turned most about rests on the turns off that axis. Their squared sum over the views, in radians, is the
    information the views hold, the board's wander ``spread_m`` the noise, and this the noise over the root
    of the information, with the ``_TURN_TRIM`` share of views that turned furthest off the axis left out.
    """
    vectors = _turn_vectors(np.asarray(head_poses, dtype=np.float64).reshape(-1, 4, 4))
    # Each view's squared turn, less the part about the main axis, which says nothing of the offset along it.
    main_axis = np.linalg.svd(vectors, full_matrices=False)[2][0]
    off_axis = np.square(vectors).sum(axis=1) - np.square(vectors @ main_axis)
    # The views that say most are the ones left out: a few stray views cannot then stand for a head that
    # otherwise held still.
    counted = len(vectors) - math.ceil(_TURN_TRIM * len(vectors))
    information = float(np.sort(off_axis)[:counted].sum())
    # With no more than rounding left to divide by, the direction is simply not pinned.
    return float(spread_m / np.sqrt(information)) if information > _NO_TURN_INFORMATION else None


def _invert_poses(poses: np.ndarray) -> np.ndarray:
    """The inverses of a stack of rigid poses, from their transposes."""
    out = np.zeros_like(poses)
    out[:, :3, :3] = poses[:, :3, :3].transpose(0, 2, 1)
    out[:, :3, 3] = -np.einsum("nij,nj->ni", out[:, :3, :3], poses[:, :3, 3])
    out[:, 3, 3] = 1.0
    return out


def _angles_deg(rotations: np.ndarray) -> np.ndarray:
    """The turn each rotation matrix of a stack makes, in degrees."""
    return np.degrees(Rotation.from_matrix(rotations).magnitude())


def board_poses_in_camera(
    views: Sequence[BoardView], intrinsics: Intrinsics
) -> list[tuple[np.ndarray, float] | None]:
    """Each view's board pose in the camera with its reprojection RMS, in order; None for a view without one.

    These do not depend on the head poses, so a caller solving the same views against several sets of head
    poses computes them once and passes them to the solve as ``board_poses``. The lens model is the
    intrinsics' own (``camera_model.board_pose``).
    """
    return [board_pose(view, intrinsics) for view in views]


def _hand_eye(method: int, world_head: np.ndarray, camera_board: np.ndarray) -> np.ndarray | None:
    """One solver's camera-on-headset pose; None when it fails or returns something that is not a rigid pose."""
    try:
        rotation, translation = cv2.calibrateHandEye(
            list(world_head[:, :3, :3]),
            list(world_head[:, :3, 3]),
            list(camera_board[:, :3, :3]),
            list(camera_board[:, :3, 3]),
            method=method,
        )
    except cv2.error:
        # Raised when the motions between the views are too alike to solve from.
        return None
    pose = homogeneous(rotation, np.asarray(translation).reshape(3))
    # Rather than fail, a solver can return NaN or a reflection when the motions leave an axis undetermined.
    rigid = (
        np.all(np.isfinite(pose))
        and np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-6)
        and np.linalg.det(pose[:3, :3]) > 0
    )
    return pose if rigid else None


def _board_turns_deg(board_world: np.ndarray) -> np.ndarray:
    """How far each view's board orientation is from the mean orientation, in degrees."""
    mean = Rotation.from_matrix(board_world[:, :3, :3]).mean().as_matrix()
    return _angles_deg(board_world[:, :3, :3] @ mean.T)


def _consistent_views(world_head: np.ndarray, camera_board: np.ndarray) -> np.ndarray:
    """Which views agree on where the board stands, under a first hand-eye fit over all of them.

    A view with a wrong pose (a mismatched head pose, a board seen too obliquely, a head position that
    leapt for a moment) puts the board somewhere else in the world than the rest do. How far "somewhere
    else" is follows the views themselves (``_BOARD_SHIFT_MEDIANS``): a rig whose views agree to 2 mm shows
    a 4 cm leap that a fixed limit of 5 cm lets through. Without a first fit there is nothing to compare
    against, and every view is kept for the solvers to judge.
    """
    first = _hand_eye(cv2.CALIB_HAND_EYE_HORAUD, world_head, camera_board)
    if first is None:
        return np.ones(len(world_head), dtype=bool)
    board_world = world_head @ first @ camera_board
    positions = board_world[:, :3, 3]
    shift = np.linalg.norm(positions - np.median(positions, axis=0), axis=1)
    limit = min(max(_BOARD_SHIFT_MEDIANS * float(np.median(shift)), MIN_BOARD_SHIFT_M), MAX_BOARD_SHIFT_M)
    return (shift < limit) & (_board_turns_deg(board_world) < MAX_BOARD_TURN_DEG)


def _method_record(head_camera: np.ndarray, world_head: np.ndarray, camera_board: np.ndarray) -> dict[str, Any]:
    """One solver's result and how still it leaves the board, which never moved, across the views."""
    board_world = world_head @ head_camera @ camera_board
    position_std = board_world[:, :3, 3].std(axis=0)
    turns = _board_turns_deg(board_world)
    return {
        "T_headset_camera": head_camera.tolist(),
        "translation_m": head_camera[:3, 3].tolist(),
        "translation_norm_m": float(np.linalg.norm(head_camera[:3, 3])),
        "rotation_rpy_deg_xyz": Rotation.from_matrix(head_camera[:3, :3]).as_euler("xyz", degrees=True).tolist(),
        "board_position_std_m": position_std.tolist(),
        "board_position_std_norm_m": float(np.linalg.norm(position_std)),
        "board_rotation_std_deg": float(turns.std()),
        "board_rotation_max_deg": float(turns.max()),
    }


def _rotation_consistency(world_head: np.ndarray, camera_board: np.ndarray) -> dict[str, float]:
    """How well the headset's turns between views match the camera's, which a rigid mount makes equal.

    A large mismatch points at head poses that do not belong to the frames: a wrong time offset, or tracking
    that drifted.
    """
    head_turns = _angles_deg((_invert_poses(world_head[1:]) @ world_head[:-1])[:, :3, :3])
    camera_turns = _angles_deg((camera_board[1:] @ _invert_poses(camera_board[:-1]))[:, :3, :3])
    # The floor keeps two views with almost no turn between them from dividing by nothing.
    relative = np.abs(head_turns - camera_turns) / np.maximum(head_turns, 1e-3)
    return {
        "headset_mean_deg": float(head_turns.mean()),
        "camera_mean_deg": float(camera_turns.mean()),
        "mean_relative_error": float(relative.mean()),
        "max_relative_error": float(relative.max()),
    }


def _posed_views(
    views: Sequence[BoardView],
    head_poses: np.ndarray,
    board_poses: Sequence[tuple[np.ndarray, float] | None],
    invert_head: bool,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """The views that give a board pose: their frames, the headset's pose in the world (forward-left-up), the
    board's pose in the camera, and the reprojection RMS of that pose."""
    recorded = np.asarray(head_poses, dtype=np.float64).reshape(-1, 4, 4)
    frames, heads, boards, errors = [], [], [], []
    for view, head, posed in zip(views, recorded, board_poses, strict=True):
        # A view without a board pose has nothing to set against its head pose.
        if posed is None:
            continue
        frames.append(view.frame)
        # The stored pose is in OpenXR axes; the calibration file describes the headset forward-left-up.
        heads.append((invert_pose(head) if invert_head else head) @ _T_OPENXR_FROM_FLU)
        boards.append(posed[0])
        errors.append(posed[1])
    if len(frames) < MIN_VIEWS:
        raise CalibrationError(
            f"Only {len(frames)} views gave a pose of the board and at least {MIN_VIEWS} are needed. "
            "Record again, keeping the board in view for longer."
        )
    return frames, np.stack(heads), np.stack(boards), np.asarray(errors)


def _run_solvers(world_head: np.ndarray, camera_board: np.ndarray) -> dict[str, dict[str, Any]]:
    """Every solver's result on the kept views, by name; a solver that gives up is left out."""
    methods = {}
    for name, method in _SOLVERS.items():
        head_camera = _hand_eye(method, world_head, camera_board)
        # One solver giving up says nothing about the others.
        if head_camera is not None:
            methods[name] = _method_record(head_camera, world_head, camera_board)
    if not methods:
        raise CalibrationError(
            "The camera's place on the headset could not be solved from this take. Record again, turning your "
            "head about more than one axis while looking at the board."
        )
    return methods


def solve_head_camera_extrinsics(
    views: Sequence[BoardView],
    head_poses: np.ndarray,
    intrinsics: Intrinsics,
    spec: BoardSpec,
    *,
    invert_head: bool = False,
    board_poses: Sequence[tuple[np.ndarray, float] | None] | None = None,
) -> dict[str, Any]:
    """Solve the camera's pose on the headset; returns the record a head-camera extrinsics file stores.

    ``head_poses[i]`` is the recorded head pose (world from head, OpenXR axes) at the time of ``views[i]``;
    with ``invert_head`` each is inverted first, for a stream recorded the other way round. Views that
    disagree on where the board stands are dropped, every OpenCV hand-eye solver is run on the rest, and the
    one that leaves the board stillest wins. Too few views, a head that hardly turned or turned about one
    axis only (``head_turn_problem``, over the views and again over those kept), fewer than half of them
    agreeing (a ``ViewsDisagreeError``), or no solver succeeding, is a ``CalibrationError``. ``board_poses``
    are the views' ``board_poses_in_camera``, for a caller that already has them.

    How still the board stands says nothing of how well the views pin the camera, so the record also carries
    what the grade needs to judge that, both over the views the solve kept: ``head_turn_spread_deg`` and
    ``position_uncertainty_m``, from the functions of those names.
    """
    # The board's pose in each view is the same whatever the head poses, so it is taken as given when it is.
    if board_poses is None:
        board_poses = board_poses_in_camera(views, intrinsics)
    frames, posed_heads, posed_boards, pnp_rms = _posed_views(views, head_poses, board_poses, invert_head)
    # Before any fit: without turns about two axes the first fit is arbitrary, would throw out sound views,
    # and the take would be refused for a board that moved.
    _require_turns(posed_heads)

    keep = _consistent_views(posed_heads, posed_boards)
    kept = int(keep.sum())
    # Views are judged against the median board position, which means nothing unless most of them share it.
    if kept < MIN_VIEWS or 2 * kept < len(keep):
        raise ViewsDisagreeError(
            f"The board seemed to move: only {kept} of {len(keep)} views agree on where it stands. Fix the board "
            "to something rigid and record again."
        )
    world_head, camera_board, pnp_rms = posed_heads[keep], posed_boards[keep], pnp_rms[keep]
    used = [frame for frame, kept_view in zip(frames, keep) if kept_view]
    # Again over the views kept, which are the ones solved from: the few views of a head on the move can be
    # the very ones dropped, leaving those of a head that held still.
    _require_turns(world_head)

    methods = _run_solvers(world_head, camera_board)
    # The board never moved, so the solver under which it wanders least is the most consistent one.
    best = min(methods, key=lambda name: methods[name]["board_position_std_norm_m"])
    head_camera = np.asarray(methods[best]["T_headset_camera"])
    turns = _angles_deg(world_head[1:, :3, :3].transpose(0, 2, 1) @ world_head[:-1, :3, :3])
    # Over every posed view, dropped ones included, so a fit to a few kept views cannot pass for a good one.
    positions = (posed_heads @ head_camera @ posed_boards)[:, :3, 3]
    shifts = np.linalg.norm(positions - np.median(positions, axis=0), axis=1)
    return {
        "frame_convention": _FRAME_CONVENTION,
        # The head poses solved against are the OpenXR ones, and the transform is right for those alone.
        POSE_SOURCE_KEY: OPENXR_POSES,
        **spec.to_record(),
        "best_method": best,
        "T_headset_camera": head_camera.tolist(),
        "T_headset_camera_openxr": (_T_OPENXR_FROM_FLU @ head_camera).tolist(),
        "n_views": len(used),
        "num_views_outlier_removed": len(frames) - len(used),
        "used_frames": used,
        "mean_pnp_reproj_rms_px": float(pnp_rms.mean()),
        "max_pnp_reproj_rms_px": float(pnp_rms.max()),
        "headset_inter_frame_rotation_deg": {
            "mean": float(turns.mean()),
            "min": float(turns.min()),
            "max": float(turns.max()),
        },
        "rotation_consistency": _rotation_consistency(world_head, camera_board),
        "head_turn_spread_deg": head_turn_spread_deg(world_head).tolist(),
        "position_uncertainty_m": position_uncertainty_m(methods[best]["board_position_std_norm_m"], world_head),
        "board_position_spread_all_views_m": float(np.percentile(shifts, 75)),
        "methods": methods,
        "invert_head": bool(invert_head),
    }


def board_position_spread_m(record: dict[str, Any]) -> float:
    """The headline error of an extrinsics record: how far its best solver leaves the static board wandering."""
    return float(record["methods"][record["best_method"]]["board_position_std_norm_m"])


def solve_with_head_direction_check(
    views: Sequence[BoardView],
    head_poses: np.ndarray,
    intrinsics: Intrinsics,
    spec: BoardSpec,
    *,
    board_poses: Sequence[tuple[np.ndarray, float] | None] | None = None,
) -> dict[str, Any]:
    """Solve with the head poses as recorded and inverted, and keep the direction the board stands stiller in.

    Which way round a pose stream is stored is the classic hand-eye mistake, and the wrong way either fails or
    leaves the board wandering by far more. The directions are compared by ``board_position_spread_all_views_m``,
    the distance from the median board position that three quarters of all posed views stay within: the best
    solver's own spread covers only the views it kept, and the wrong direction can keep a handful that fit.
    The inverted reading must leave the board ``_INVERSION_MARGIN`` times stiller to win, because with only
    a few views both readings fit and the recorder is known to write the poses the first way.

    The record says which was kept (``invert_head``) and that spread for both (``invert_head_spread_m``, None
    for a direction that could not be solved). When neither can be solved, the failure as recorded is raised.
    ``board_poses`` are the views' ``board_poses_in_camera``, for a caller that already has them.
    """
    # Both directions look at the same views, so the board is posed in them once.
    if board_poses is None:
        board_poses = board_poses_in_camera(views, intrinsics)
    solved: dict[bool, dict[str, Any]] = {}
    failures: list[CalibrationError] = []
    for invert in (False, True):
        try:
            solved[invert] = solve_head_camera_extrinsics(
                views, head_poses, intrinsics, spec, invert_head=invert, board_poses=board_poses
            )
        except CalibrationError as error:
            failures.append(error)
    if not solved:
        raise failures[0]
    spreads = {invert: record["board_position_spread_all_views_m"] for invert, record in solved.items()}
    # A direction that could not be solved loses to one that could, whatever the margin.
    as_recorded, inverted = spreads.get(False, np.inf), spreads.get(True, np.inf)
    record = solved[bool(_INVERSION_MARGIN * inverted < as_recorded)]
    record["invert_head_spread_m"] = {"false": spreads.get(False), "true": spreads.get(True)}
    return record


def _solve_views_with_head_pose(
    views: Sequence[BoardView],
    head_poses: np.ndarray,
    valid: np.ndarray,
    board_poses: Sequence[tuple[np.ndarray, float] | None],
    intrinsics: Intrinsics,
    spec: BoardSpec,
) -> dict[str, Any]:
    """The solve, with the head-direction check, from the views that have a head pose under one camera lag."""
    kept = np.flatnonzero(valid)
    # What few views remain when most have no head pose could be fitted at almost any lag, and would win.
    if 2 * len(kept) < len(views):
        raise CalibrationError(
            f"Only {len(kept)} of {len(views)} views of the board have a head pose. Check the headset was tracked "
            "throughout the take, and record again."
        )
    return solve_with_head_direction_check(
        [views[i] for i in kept], head_poses[kept], intrinsics, spec, board_poses=[board_poses[i] for i in kept]
    )


def solve_with_latency_search(
    views: Sequence[BoardView],
    head_poses_at_lag: Callable[[float], tuple[np.ndarray, np.ndarray]],
    intrinsics: Intrinsics,
    spec: BoardSpec,
    *,
    given_s: float,
    half_range_s: float,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Solve at the camera lag, near the given one, under which the board stands stillest.

    A camera's frames are exposed some time before the times recorded for them, and a lag that is off pairs
    every frame with the head pose of another moment. ``head_poses_at_lag(lag_s)`` gives, for each view, the
    head pose when its frame is taken to be ``lag_s`` older than recorded, and whether there is one. Lags from
    ``given_s - half_range_s`` to ``given_s + half_range_s`` are tried ``LATENCY_STEP_S`` apart, each solved
    with the head-direction check from the views that have a head pose under it, and compared by
    ``board_position_spread_all_views_m``. A lag that cannot be solved, or under which fewer than half the
    views have a head pose, is passed over.

    The best lag is the one nearest the given lag among those the data does not tell apart from the stillest
    (``_LATENCY_TIE_RATIO``). It is adopted when the given lag could not be solved, or when it cuts the given
    lag's spread by enough to matter, as a share and as a distance (``_LATENCY_MIN_GAIN_RATIO``,
    ``_LATENCY_MIN_GAIN_M``); otherwise the given lag is kept, so that noise is not chased. The record
    is the adopted lag's, with ``camera_latency_s`` (the lag it used) and ``camera_latency_search``
    (``half_range_s``, ``step_s``, ``given_s``, ``best_s``, ``spread_at_given_m``, None when the given lag
    could not be solved, ``spread_at_best_m``, ``adopted`` and ``at_range_end``). When no lag can be solved,
    the failure at the given lag is raised.

    ``at_range_end`` says an adopted lag may not be the true one: the first or the last lag tried is among
    those the data does not tell apart from the best, so the board may stand stiller still beyond the range.
    """
    board_poses = board_poses_in_camera(views, intrinsics)
    steps = max(int(half_range_s / LATENCY_STEP_S + 1e-9), 0)
    solved: dict[int, dict[str, Any]] = {}
    failure_at_given: CalibrationError | None = None
    for done, step in enumerate(range(-steps, steps + 1), start=1):
        # A frame moved past the end of the tracking by this lag has no head pose, and is marked so.
        poses, valid = head_poses_at_lag(given_s + step * LATENCY_STEP_S)
        try:
            solved[step] = _solve_views_with_head_pose(views, poses, valid, board_poses, intrinsics, spec)
        except CalibrationError as error:
            # Most wrong lags cannot be solved at all; only the given one's failure is worth reporting.
            if step == 0:
                failure_at_given = error
        if progress is not None:
            progress(done / (2 * steps + 1), f"Trying camera lags: {done} of {2 * steps + 1}")
    if not solved:
        raise failure_at_given

    spreads = {step: record["board_position_spread_all_views_m"] for step, record in solved.items()}
    # Among lags the data does not tell apart, the one that changes the given lag least.
    near_ties = [step for step in spreads if spreads[step] <= _LATENCY_TIE_RATIO * min(spreads.values())]
    best = min(near_ties, key=lambda step: (abs(step), spreads[step]))
    adopted = 0 not in spreads or (
        spreads[best] <= (1.0 - _LATENCY_MIN_GAIN_RATIO) * spreads[0]
        and spreads[best] <= spreads[0] - _LATENCY_MIN_GAIN_M
    )
    used = best if adopted else 0
    # Asked of the near ties and not of the best lag alone: the tie rule takes the lag nearest the given one,
    # which with a slowly moving head lies a step or two inside the range while the end is as good.
    at_range_end = adopted and (min(near_ties) == -steps or max(near_ties) == steps)
    # A lag built from steps is rounded to the microsecond, to read as the number it stands for; the given
    # lag comes back as it was given.
    lags = {
        step: float(given_s) if step == 0 else round(given_s + step * LATENCY_STEP_S, 6) for step in (used, best)
    }
    record = solved[used]
    record["camera_latency_s"] = lags[used]
    record["camera_latency_search"] = {
        "half_range_s": float(half_range_s),
        "step_s": LATENCY_STEP_S,
        "given_s": float(given_s),
        "best_s": lags[best],
        "spread_at_given_m": spreads.get(0),
        "spread_at_best_m": spreads[best],
        "adopted": bool(adopted),
        "at_range_end": bool(at_range_end),
    }
    return record
