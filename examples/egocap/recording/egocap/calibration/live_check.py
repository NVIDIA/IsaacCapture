# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A live check of the installed head-camera calibration, with no solve.

A board that stands still is watched by a head that moves. The first good views fix where the board stands in
the world: its pose in the camera through the installed lens, carried to the world through the installed camera
position and the head pose. From then on the head pose of each picture alone says where the board's corners
should appear, and how far that is from where they do appear is the error, in pixels, of the installed
calibration together with the tracking and its timing.

The verdict grades what the views can show, each figure against the solve's own limit for it. The board
never moved, so where it seems to stand from view to view is explained as far as it can be: a camera that
sits elsewhere on the headset than the file says carries the board's place round with the head's turning, and
a camera whose pictures are older or newer than its stored lag says carries it along with the head's motion.
The offset and the lag that explain the wander best are graded, beside the wander itself and how well the
board's poses fit the picture (``grading.grade_extrinsics``). An offset along an axis shows only in turns
about the other two, so there is no verdict until the head has turned about a second axis, as for a solve;
and a lag shows only while the head moves, so a verdict from pictures of a still head says the lag was not
tested.

A picture's head pose is the one at the picture's own time, found between the tracking samples either side
of it: the newest sample is later than the picture by the camera's delay, and a turning head is elsewhere by
then.

Nothing is solved, read from disk or written here: the caller hands in the calibration to check.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .board import BoardDetector, BoardSpec, BoardView, as_gray
from .camera_model import board_pose, project, reprojection_rms
from .extrinsics import LATENCY_STEP_S, TRACK_FROZEN_M_PER_DEG, HeadTrackReader, head_turn_problem
from .files import Intrinsics
from .frames import invert_pose, openxr_poses_to_flu
from .grading import (
    BAD,
    EXTRINSICS_PNP_RMS_PX,
    EXTRINSICS_SPREAD_M,
    EXTRINSICS_UNCERTAINTY_M,
    grade_extrinsics,
    grade_under,
    worst_grade,
)

#: How many good views the board's place is fixed from. The middle one of them is taken, so one view of a
#: board that was still settling does not set the place.
ANCHOR_VIEWS = 5
#: The fewest corners a view must show to be used: fewer fix the board's pose too loosely to hold a
#: prediction against.
MIN_CORNERS = 8
#: How far the head must have turned or moved from where the board's place was fixed for a view to test the
#: calibration: seen from the same head pose, the board is predicted where it was seen whatever the files say.
MOVED_TURN_DEG = 5.0
MOVED_SHIFT_M = 0.05
#: What a verdict needs: this many such views, and a head that turned this far in one of them.
VIEWS_NEEDED = 10
TURN_NEEDED_DEG = 15.0
#: How fast the head's motion may carry the board's place, in meters a second, in a picture the place is fixed
#: from: a picture taken while the head moves puts the place off by that speed times any error in the lag.
STILL_M_PER_S = 0.05
#: Over how long either side of a picture the head's motion at the picture's time is read from the track.
_RATE_SPAN_S = 0.02
#: The camera's lag as the wander implies it, against the step a solve searches the lag in: within one step
#: it is as right as a solve makes it, and beyond two it is plainly wrong.
CAMERA_LAG_OFF_S = (LATENCY_STEP_S, 2 * LATENCY_STEP_S)
#: No picture places the board more closely than this, however well a fit explains the views: the least
#: noise the offset and the lag are taken to be known against.
_PLACE_NOISE_M = 0.0005

#: How far apart the two tracking samples either side of a picture may lie for its head pose to be found
#: between them, and for how long samples are kept to find it: a picture is never older than this.
MAX_POSE_GAP_S = 0.1
_POSE_MEMORY_S = 3.0

#: Where the check stands.
FIXING, CHECKING = "fixing", "checking"
#: Why a picture could not be judged, each with what to do; None for one that was.
NO_HEAD_POSE = "Head tracking is not arriving: check the headset is on and tracked."
HEAD_LOST = (
    "The headset has lost its position: look around the room until it finds it again. The check starts over "
    "from where the board stands then."
)
NOT_FOUND = "The board is not found in the picture: point the camera at it, and move slowly."
TOO_LITTLE = "Too little of the board is readable in this picture: show more of it."
HEAD_MOVING = (
    "Hold your head still for a moment, with the board in view: the check is fixing where the board stands."
)
MOVE_HEAD = "Turn and tilt your head, and step to the side, keeping the board in view. The board must not move."
HOLD_STILL = "Keep the board in view, and the board and your head still, while the check fixes where it stands."
ENOUGH = "Enough has been seen: the verdict is below. Go on moving to keep watching it, or stop the check."
#: Why enough views by the count still give no verdict, and what to do about either.
SECOND_AXIS = (
    "No verdict yet: your head has turned about one axis only, so the camera's place along that axis is not "
    "tested."
)
NOT_PINNED = "No verdict yet: the views so far do not pin the camera's place closely enough to grade it."
TILT_TOO = "Nod and tilt your head as well as turning it, keeping the board in view. The board must not move."
#: Said beside a verdict that rests on pictures none of which could show a wrong lag.
LAG_UNTESTED = (
    "The camera's lag is not tested yet: it shows only in pictures taken while your head moves. Keep moving "
    "slowly with the board in view to test it."
)


def _least_squares(columns: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unknowns that best explain ``values`` as ``columns`` times them, and how closely the views pin
    them: their covariance, from what the fit leaves unexplained and never from less than a picture's own
    noise in placing a board."""
    answer = np.linalg.lstsq(columns, values, rcond=None)[0]
    left = values - columns @ answer
    variance = max(float(left @ left) / max(len(values) - columns.shape[1], 1), _PLACE_NOISE_M**2)
    return answer, variance * np.linalg.pinv(columns.T @ columns)


def _told(value: float, deviation: float, limit: float) -> bool:
    """Whether a figure found to within ``deviation`` can be graded against ``limit``: the views pin it to
    within half the limit, so that noise alone does not carry a sound one over it, or it lies beyond the
    limit by more than twice what they leave open."""
    return deviation < limit / 2 or value - 2 * deviation > limit


def _turn_deg(pose: np.ndarray, reference: np.ndarray) -> float:
    """The angle between two poses' orientations, in degrees."""
    return float(np.degrees(Rotation.from_matrix(reference[:3, :3].T @ pose[:3, :3]).magnitude()))


def _usable(pose: Any) -> np.ndarray | None:
    """A head pose as a 4x4 array, or None for what is no pose: one with holes in it, or no rotation."""
    pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    return pose if np.all(np.isfinite(pose)) and np.linalg.det(pose[:3, :3]) > 0.0 else None


def _between(earlier: tuple[float, np.ndarray], later: tuple[float, np.ndarray], seconds: float) -> np.ndarray:
    """The pose at ``seconds`` between two timed poses: the position along the line between them, the
    orientation along the shortest turn, as the time aligner places a pose between two samples."""
    (start, first), (end, second) = earlier, later
    share = (seconds - start) / (end - start)
    pose = np.eye(4)
    pose[:3, 3] = (1.0 - share) * first[:3, 3] + share * second[:3, 3]
    turns = Rotation.from_matrix(np.stack([first[:3, :3], second[:3, :3]]))
    pose[:3, :3] = Slerp([0.0, 1.0], turns)([share]).as_matrix()[0]
    return pose


class LiveCheck:
    """Checks one camera's installed calibration against live pictures of a board that stands still.

    ``camera`` is the camera as the pictures show it: the installed lens file, or for a camera whose video is
    corrected the camera its rectification made. ``headset_camera`` is the installed camera position
    (``T_headset_camera``, in the headset's forward-left-up frame). One instance follows one check; a
    position that leaps or is lost starts it over, since the board's place was fixed in the frame it left.
    """

    def __init__(
        self, spec: BoardSpec, camera: Intrinsics, headset_camera: np.ndarray, image_size_wh: Any
    ) -> None:
        """Start a check of ``camera`` and ``headset_camera`` on pictures of ``image_size_wh``."""
        self._detector = BoardDetector(spec)
        self._camera = camera
        self._headset_camera = np.asarray(headset_camera, dtype=np.float64)
        self._size = (int(image_size_wh[0]), int(image_size_wh[1]))
        self._reader = HeadTrackReader()
        # The head poses of the last few seconds, oldest first, to find a picture's own between.
        self._track: deque[tuple[float, np.ndarray]] = deque()
        # The stretch of sound tracking the last picture lay in: what is fixed was fixed in that one.
        self._stretch = 0
        self._restarts = 0
        self._start_over()

    def _start_over(self) -> None:
        """Forget where the board stands and everything measured against it."""
        # The views the place is being fixed from: the board in the world, the head pose it was seen from,
        # how well the board's pose fitted the picture, and how fast the head carried the board's place.
        self._fixing: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []
        self._anchor: np.ndarray | None = None
        self._anchor_head: np.ndarray | None = None
        # Of the view the place was fixed from and of every view that tested it: where the board stood, the
        # head pose it was seen from, how fast the head carried its place, how well its pose fitted the
        # picture, and (of the tested ones) the error of the prediction.
        self._positions: list[np.ndarray] = []
        self._heads: list[np.ndarray] = []
        self._rates: list[np.ndarray] = []
        self._fits: list[float] = []
        self._errors: list[float] = []
        self._largest_turn = 0.0

    def _take_in(self, head_track: Sequence[tuple[float, Any]]) -> None:
        """Keep the head poses that arrived, for the reader of the head track and to find a picture's between."""
        arrived = [(float(seconds), _usable(pose)) for seconds, pose in head_track]
        latest = self._track[-1][0] if self._track else -np.inf
        for seconds, pose in arrived:
            # A pose that is none, or not later than the last, places nothing.
            if pose is not None and seconds > latest:
                self._track.append((seconds, pose))
                latest = seconds
        if self._track:
            while self._track[0][0] < latest - _POSE_MEMORY_S:
                self._track.popleft()
        usable = [(seconds, pose) for seconds, pose in arrived if pose is not None]
        if usable:
            self._reader.add([seconds for seconds, _ in usable], [pose for _, pose in usable])

    def _pose_at(self, seconds: float) -> np.ndarray | None:
        """The head pose at a picture's time, from the two samples either side of it; None when the track
        does not reach that time, or has a hole there."""
        earlier = later = None
        for sample in self._track:
            if sample[0] <= seconds:
                earlier = sample
            elif later is None:
                later = sample
        if earlier is None or later is None or later[0] - earlier[0] > MAX_POSE_GAP_S:
            return None
        return _between(earlier, later, seconds)

    def _carried(self, picture_seconds: float, head_board: np.ndarray) -> np.ndarray:
        """How fast the head's own motion carries the board's place at a picture's time, in meters a second
        along the world's axes: the place moves that far, per second of error in the picture's time.
        ``head_board`` is the board in the head's forward-left-up frame. Zero where the track holds no pose
        either side of the picture to read the motion from."""
        sides = []
        for seconds in (picture_seconds - _RATE_SPAN_S, picture_seconds, picture_seconds + _RATE_SPAN_S):
            pose = self._pose_at(seconds)
            if pose is not None:
                sides.append((seconds, (openxr_poses_to_flu(pose) @ head_board)[:3, 3]))
        if len(sides) < 2:
            return np.zeros(3)
        (start, first), (end, last) = sides[0], sides[-1]
        return (last - first) / (end - start)

    def _head_state(
        self, picture_seconds: float, head_track: Sequence[tuple[float, Any]]
    ) -> tuple[np.ndarray | None, str | None]:
        """The head pose at the picture's time in the world's forward-left-up axes, or why there is none to
        use. A leap starts the check over, and so does a lost position: the headset's world is then another."""
        self._take_in(head_track)
        per_degree = self._reader.reading()
        unusable = self._reader.unusable_spans
        lost = (per_degree is not None and per_degree < TRACK_FROZEN_M_PER_DEG) or bool(
            unusable and picture_seconds <= unusable[-1][1]
        )
        # The stretch this picture lies in, not how many there have been: a position that leaps away and back
        # returns to its first stretch and adds none, and what was fixed while it was away is in the other.
        stretch = int(self._reader.stretches([picture_seconds])[0])
        leapt = stretch >= 0 and stretch != self._stretch
        if stretch >= 0:
            self._stretch = stretch
        if (lost or leapt) and (self._anchor is not None or self._fixing):
            self._restarts += 1
            self._start_over()
        if lost:
            return None, HEAD_LOST
        pose = self._pose_at(picture_seconds)
        if pose is None:
            return None, NO_HEAD_POSE
        return openxr_poses_to_flu(pose), None

    def _board_view(self, frame: np.ndarray) -> tuple[BoardView | None, str | None]:
        """The board as one picture shows it, in the full picture's pixels, or why it cannot be used."""
        gray = as_gray(frame)
        detection = self._detector.detect(gray)
        if detection is None:
            return None, NOT_FOUND
        # Corners are placed in the picture's own pixels, whatever size the frame was handed in at.
        scale = (self._size[0] / gray.shape[1], self._size[1] / gray.shape[0])
        points = (detection.corners.astype(np.float64) * scale).astype(np.float32)
        view = BoardView(0, detection.ids, points, self._detector.object_points(detection))
        if view.corners < MIN_CORNERS:
            return view, TOO_LITTLE
        return view, None

    def _fix(self, world_board: np.ndarray, world_head: np.ndarray, fit: float, rate: np.ndarray) -> bool:
        """Take one more view towards the board's place, and fix it once there are enough. False, with the
        view left out, for one taken while the head was moving: its place is off by any error in the lag."""
        if float(np.linalg.norm(rate)) > STILL_M_PER_S:
            return False
        self._fixing.append((world_board, world_head, fit, rate))
        if len(self._fixing) < ANCHOR_VIEWS:
            return True
        places = np.asarray([board[:3, 3] for board, _, _, _ in self._fixing])
        # The view nearest the middle of them all: a pose that was really seen, not an average of turns.
        middle = int(np.argmin(np.linalg.norm(places - np.median(places, axis=0), axis=1)))
        self._anchor, self._anchor_head, fitted, carried = self._fixing[middle]
        self._positions, self._heads, self._rates = [self._anchor[:3, 3]], [self._anchor_head], [carried]
        self._fits = [fitted]
        self._fixing = []
        return True

    def _test(
        self,
        view: BoardView,
        world_camera: np.ndarray,
        camera_board: np.ndarray,
        world_head: np.ndarray,
        fit: float,
        rate: np.ndarray,
    ) -> tuple[float | None, list[list[float]]]:
        """Hold one view against the board's fixed place: the error in pixels between the corners seen and
        the corners the head pose predicts, and where those are predicted. Counted towards the verdict only
        when the head has moved from where the place was fixed: seen from there, any files predict it right."""
        predicted_pose = invert_pose(world_camera) @ self._anchor
        error = reprojection_rms(view, predicted_pose, self._camera)
        board = view.object_points.astype(np.float64)
        points = project(board @ predicted_pose[:3, :3].T + predicted_pose[:3, 3], self._camera)
        # A board predicted behind the camera, or past what the lens model reaches, has no pixels to draw.
        if not np.isfinite(error) or not np.all(np.isfinite(points)):
            return None, []
        turn = _turn_deg(world_head, self._anchor_head)
        shift = float(np.linalg.norm(world_head[:3, 3] - self._anchor_head[:3, 3]))
        if turn >= MOVED_TURN_DEG or shift >= MOVED_SHIFT_M:
            self._errors.append(error)
            self._positions.append((world_camera @ camera_board)[:3, 3])
            self._heads.append(world_head)
            self._rates.append(rate)
            self._fits.append(fit)
            self._largest_turn = max(self._largest_turn, turn)
        return error, points.tolist()

    def _implied(self) -> tuple[float, float, float | None]:
        """What the board's wander implies of the files, over the view the place was fixed from and those
        that tested it: how far the camera sits from where the file has it, how closely the views pin that,
        and how far the camera's lag is off (None when the views cannot tell a lag from their own noise).

        The board stood still at ``c``. A camera that sits ``d`` from its file, in the headset's axes, puts
        the board at ``c + R d`` in a view whose head is turned by ``R``; pictures that are ``t`` seconds
        older than their stored lag says put it ``t`` times the speed the head carried its place at further
        on. ``c``, ``d`` and ``t`` are found together by least squares, each with how closely the views pin
        it. A positive lag means the pictures are older than the file says.
        """
        heads, rates = np.asarray(self._heads), np.asarray(self._rates)
        places = np.asarray(self._positions).reshape(-1)
        turned = np.concatenate([np.hstack([np.eye(3), head[:3, :3]]) for head in heads])
        lag = None
        # A lag shows only in pictures taken while the head moved; with none, there is no column to fit.
        if np.any(rates):
            answer, pinned = _least_squares(np.hstack([turned, rates.reshape(-1, 1)]), places)
            if _told(abs(float(answer[6])), float(np.sqrt(pinned[6, 6])), CAMERA_LAG_OFF_S[0]):
                lag = float(answer[6])
        if lag is None:
            answer, pinned = _least_squares(turned, places)
        # Along the direction the views pin least.
        loosest = float(np.sqrt(np.linalg.eigvalsh(pinned[3:6, 3:6]).max()))
        return float(np.linalg.norm(answer[3:6])), loosest, lag

    def _judged(self, spread: float, pnp: float) -> dict[str, Any]:
        """The verdict on views that are enough by their count, or why there is none yet, with the offset
        and the lag the wander implies and what is to be said beside the verdict."""
        nothing = {"verdict": None, "camera_offset_m": None, "camera_offset_uncertainty_m": None}
        nothing = {**nothing, "camera_lag_off_s": None, "notes": []}
        # A camera's offset along an axis shows only in turns about the other two, as in a solve: until the
        # head has turned about a second axis there is an offset no view tests, and no fit to find it by.
        if head_turn_problem(np.asarray(self._heads)) is not None:
            return {**nothing, "no_verdict": SECOND_AXIS}
        offset, uncertainty, lag = self._implied()
        implied = {"camera_offset_m": offset, "camera_offset_uncertainty_m": uncertainty, "camera_lag_off_s": lag}
        fit = grade_extrinsics(spread, pnp)
        # A wander or a fit that is bad stays bad whatever the offset turns out to be. Short of that, an
        # offset the views leave open cannot be told from a sound one.
        if fit != BAD and not _told(offset, uncertainty, EXTRINSICS_UNCERTAINTY_M[0]):
            return {**nothing, **implied, "no_verdict": NOT_PINNED}
        grades = [fit, grade_under(offset, EXTRINSICS_UNCERTAINTY_M)]
        if lag is not None:
            grades.append(grade_under(abs(lag), CAMERA_LAG_OFF_S))
        notes = [] if lag is not None else [LAG_UNTESTED]
        return {**implied, "verdict": worst_grade(grades), "no_verdict": None, "notes": notes}

    def _figures(self) -> dict[str, Any]:
        """What the tested views amount to, and the verdict once they can carry one."""
        errors = np.asarray(self._errors)
        views = len(errors)
        spread = pnp = None
        if views:
            # The solve's own two figures, over the view the place was fixed from and those that tested it:
            # how far the board, which never moved, seems to stand from view to view, and how well its poses
            # fit the picture.
            spread = float(np.linalg.norm(np.asarray(self._positions).std(axis=0)))
            pnp = float(np.mean(self._fits))
        judged = {"verdict": None, "no_verdict": None, "camera_offset_m": None, "notes": []}
        judged = {**judged, "camera_offset_uncertainty_m": None, "camera_lag_off_s": None}
        if views >= VIEWS_NEEDED and self._largest_turn >= TURN_NEEDED_DEG:
            judged = self._judged(spread, pnp)
        return {
            "views": views,
            "views_needed": VIEWS_NEEDED,
            "head_turn_deg": self._largest_turn,
            "head_turn_needed_deg": TURN_NEEDED_DEG,
            "rms_px": float(np.sqrt(np.mean(errors**2))) if views else None,
            "worst_px": float(errors.max()) if views else None,
            "board_wander_m": spread,
            "pose_fit_px": pnp,
            "limits": {
                "board_wander_m": list(EXTRINSICS_SPREAD_M),
                "pose_fit_px": list(EXTRINSICS_PNP_RMS_PX),
                "camera_offset_m": list(EXTRINSICS_UNCERTAINTY_M),
                "camera_lag_off_s": list(CAMERA_LAG_OFF_S),
            },
            # Enough has been seen once there is a verdict: views that cannot carry one are not enough yet.
            "enough": judged["verdict"] is not None,
            **judged,
        }

    def observe(
        self, frame: np.ndarray, picture_seconds: float, head_track: Sequence[tuple[float, Any]] = ()
    ) -> dict[str, Any]:
        """Take in one picture (grayscale or BGR), the time it was taken at, and every head pose that arrived
        since the last picture as ``(seconds, pose)`` pairs on the same clock, oldest first; poses are 4x4
        world-from-head in OpenXR axes. Returns what the check knows now, as plain JSON data.

        ``picture_seconds`` is the picture's time on the tracking's clock, the camera's lag behind the
        tracking taken off. ``judged`` says whether this picture could be held against the calibration and
        ``cannot_judge`` why not. ``error_px`` is this picture's error; ``corner_points`` and
        ``predicted_points`` are where its corners are and where they were predicted, for an overlay.
        ``verdict`` is the grade once the views can carry one and ``no_verdict`` why they cannot yet;
        ``camera_offset_m`` and ``camera_lag_off_s`` are what the board's wander implies of the camera's
        place and lag, and ``notes`` what is to be said beside the verdict.
        """
        world_head, problem = self._head_state(picture_seconds, head_track)
        view, unseen = self._board_view(frame)
        seen = [] if view is None else view.image_points.astype(np.float64).tolist()
        error, predicted = None, []
        problem = problem or unseen
        posed = board_pose(view, self._camera) if problem is None else None
        if problem is None and posed is None:
            problem = TOO_LITTLE
        if posed is not None:
            camera_board, fit = posed
            world_camera = world_head @ self._headset_camera
            rate = self._carried(picture_seconds, self._headset_camera @ camera_board)
            if self._anchor is not None:
                error, predicted = self._test(view, world_camera, camera_board, world_head, fit, rate)
            elif not self._fix(world_camera @ camera_board, world_head, fit, rate):
                problem = HEAD_MOVING
        figures = self._figures()
        phase = FIXING if self._anchor is None else CHECKING
        if problem is not None:
            hint = problem
        elif phase == FIXING:
            hint = HOLD_STILL
        elif figures["no_verdict"] is not None:
            hint = TILT_TOO
        else:
            hint = ENOUGH if figures["enough"] else MOVE_HEAD
        return {
            "image_size_wh": list(self._size),
            "phase": phase,
            "fixing": {"views": len(self._fixing), "views_needed": ANCHOR_VIEWS},
            "judged": problem is None,
            "cannot_judge": problem,
            "board_visible": view is not None,
            "corners": len(seen),
            "corner_points": seen,
            "predicted_points": predicted,
            "error_px": error,
            "restarts": self._restarts,
            "hints": [hint],
            **figures,
        }
