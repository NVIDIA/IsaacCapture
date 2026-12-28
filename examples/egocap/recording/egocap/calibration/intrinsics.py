# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera intrinsics from views of the board: a camera matrix and the distortion coefficients of one of the
two lens models ``files`` names, OpenCV's radial-tangential one (pinhole) or its fisheye one.

The camera is solved twice. The first solve shows which views disagree with the rest (a blurred frame, a
corner matched to the wrong place); those are dropped and the camera is solved again from the others. A
fisheye solve goes round again while its views still disagree: its solver hides one wild view behind another.

A small reprojection error says the model fits the views it was given, not that those views fix the camera:
views that are alike fit any focal length, and a few views fit almost any fisheye. The record therefore also
says how much the views used can be trusted to pin the camera (``corner_coverage``, ``tilt_spread``,
``focal_uncertainty``) and how far out the lens was seen (``max_field_angle_deg``), for the grade.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .board import BoardSpec, BoardView, CalibrationError
from .camera_model import field_angle_deg, field_limit_deg, picture_corner_angle_deg, posed_projection
from .files import DISTORTION_NAMES, FISHEYE, PINHOLE, Intrinsics

#: Fewest usable views each lens model is solved from. A fisheye fits a handful of views whatever the lens,
#: at the same RMS. On synthetic lenses of 90 to 135 degrees across, well-tilted views, corners found to
#: 0.5 px, 40 takes each: from 4 to 6 views 35 to 38% of solves were over 5 px off at the picture's corners
#: and the worst 58 to 193 px; from 7, 28% and 23 px; from 8, 18% and 11 px.
MIN_VIEWS = {PINHOLE: 4, FISHEYE: 8}
#: Fewest corners a view must show to be used. OpenCV's fisheye solver gives up on a take that holds a view
#: of exactly four: one such view among 19 whole ones failed 7 of 8 takes, views of five or more none of 72.
MIN_CORNERS = {PINHOLE: 4, FISHEYE: 5}
#: Fewest corners a fisheye view must show off the row or column of the board that holds most of them.
#: OpenCV's fisheye solver starts each view's pose from a flat picture of the board, which a line of corners
#: with one beside it hardly gives: it poses such a view anywhere, and then gives up on the whole take.
#: Measured on 84 synthetic takes of a 128-degree lens, 27 whole views and three of one row and one corner
#: of the next: the solver finished from no start in 25 and left 6 more fitted too poorly to install; with
#: the three left out all 84 solved to the lens. With a second corner beside the row the solver kept the
#: three views and solved 60 of 60. The radial-tangential solver used the views of one corner in 12 of 12.
_FISHEYE_OFF_LINE = 2
#: How many times the views that disagree with the rest are dropped and the camera solved again. The
#: radial-tangential solver takes a wild view in its stride, and one pass is what its limits were measured
#: with. OpenCV's fisheye solver poses a wild view anywhere, and a solve that holds three may show two of
#: them and the third only once those are gone. On the 84 takes above, their three views counted as usable
#: for the measurement: one pass left 9 solves still holding one of the three and graded bad, three passes
#: none. In both, 3 takes stayed unsolved, no start having got through its first stage.
_OUTLIER_ROUNDS = {PINHOLE: 1, FISHEYE: 3}
#: Cells (columns, rows) the picture is divided into when measuring how much of it the corners reached.
COVERAGE_GRID = (8, 6)
#: The picture's four corners, in the order ``corner_reach`` reports them.
PICTURE_CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")
#: Smallest eigenvalue, of a normal matrix scaled to a unit diagonal, below which the views leave some
#: combination of the camera's parameters undetermined.
_SINGULAR = 1e-10

# OpenCV's fisheye solver walks downhill from where it is put, and from a poor place it raises or settles
# far off without a word. It is therefore started from several places, each time with the last two
# coefficients held at zero first, and the best fit is kept. Measured on 321 synthetic lenses of 60 to 170
# degrees across, 8 to 30 views each: the first start alone found the fit in 318, some start in all; a start
# that settled elsewhere ended at 36 px or more, ten times the best; and without the first stage the widest
# start failed 41 to 53 times of 54 where staged it failed 0 to 18.

#: Skew stays zero because OpenCV's fisheye projection ignores it; the conditioning check is left off
#: because it refuses sound takes.
_FISHEYE_FLAGS = (
    cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
)
_FISHEYE_FIRST_STAGE = _FISHEYE_FLAGS | cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4
_FISHEYE_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)
#: Focal lengths the solver is started from, as multiples of half the picture's longer side.
_FISHEYE_FOCAL_LADDER = (1.0, 1.35, 0.75, 1.8)
#: A start that fits this well found the lens, and no other is tried: see the figures above.
_FISHEYE_GOOD_RMS_PX = 3.0

# OpenCV's radial-tangential solver walks downhill too. From its own start it settles, on a wide lens seen
# with little tilt, at a focal length 5 to 20% off with a fit all but as good as the true one's, and the
# views then look as if they pinned it. It is therefore run again from a ladder of focal lengths, and a
# ladder start is taken only when it fits clearly better. Measured on two sets of 1320 synthetic takes (12
# and 30 views tilted from not at all to 35 degrees, corners found to 0.2 px), each take solved from
# OpenCV's start alone and with the ladder. On the first set (lenses drawn around three cameras, some with a
# curve that turns inside the picture): graded excellent while over 5% off in focal length, 13 takes and
# none; 98 takes came to within 1% of the true focal length and none left it. On the second (focal lengths
# of 0.4 to 2 times the picture's longer side, every curve rising past the picture's corners): 4 takes and
# none; over 2% off, 5 and 1; 28 came to within 1% and none left it. Each rung costs one more run of the
# solver, a quarter of a second for 30 views.

#: Focal lengths the radial-tangential solver is started from beside its own start, as multiples of the
#: picture's longer side. A run started between 0.7 and 1.5 times the true focal length ended within 1% of it
#: 92 to 95 times in 100, one started below half of it or above 2.2 times it 35 to 39; two more rungs above
#: these found no more fits, and rungs placed around OpenCV's own answer found fewer.
_PINHOLE_FOCAL_LADDER = (0.4, 0.6, 0.9, 1.35)
#: How much lower, as a share, a ladder start's error must be for it to be taken over OpenCV's own start.
#: Two runs that end at one fit differ by less than this where they stopped: of 792 such takes, taking the
#: lowest error outright moved 8 that were within 1% of the true focal length away from it, each for a gain
#: under 0.2%, and a bar anywhere from 0.2% to 1% moved none.
_PINHOLE_GAIN = 0.01


#: What a run of either OpenCV solver comes to: RMS, camera matrix, coefficients and each view's pose.
_Solved = tuple[float, np.ndarray, np.ndarray, Sequence[np.ndarray], Sequence[np.ndarray]]
#: What the operator is told when no solver run gets anywhere.
_UNSOLVED = (
    "The intrinsics could not be solved from these views. Record again, viewing the board from different angles."
)


@dataclass(frozen=True)
class _Fit:
    """One solve over some views: the camera, the board's pose in each view, and how well it all fits."""

    rms: float
    camera: Intrinsics
    #: Each view's pose as a rotation vector and a translation, in the order of the views.
    poses: list[tuple[np.ndarray, np.ndarray]]
    #: Each view's own reprojection RMS in pixels.
    per_view: list[float]
    #: The focal lengths' relative uncertainty; None when the views do not determine the camera.
    focal_uncertainty: float | None
    #: False for a fisheye fit no start carried past its first stage. Such a fit shows which views disagree
    #: with the rest, and is good for nothing else.
    complete: bool = True


def corner_coverage(views: Sequence[BoardView], image_size_wh: tuple[int, int]) -> float:
    """The share of the picture, in ``COVERAGE_GRID`` cells, that holds a corner of at least one view.

    The lens model is only known where corners were seen: outside that part it is an extrapolation.
    """
    columns, rows = COVERAGE_GRID
    covered = np.zeros((rows, columns), dtype=bool)
    for view in views:
        # A corner found a hair outside the picture belongs to the cell at its edge.
        column = np.clip((view.image_points[:, 0] / image_size_wh[0] * columns).astype(int), 0, columns - 1)
        row = np.clip((view.image_points[:, 1] / image_size_wh[1] * rows).astype(int), 0, rows - 1)
        covered[row, column] = True
    return float(covered.mean())


def corner_reach(views: Sequence[BoardView], image_size_wh: tuple[int, int]) -> np.ndarray:
    """How far into each corner of the picture the views' corners were seen, in the order of
    ``PICTURE_CORNERS``: per quarter of the picture, the furthest a corner in it lies from the picture's
    middle, as a share of the way to the picture's own corner; 0 for a quarter that holds none.

    It needs no lens model, so a take can be judged by it while it is recorded, and frames compared by it
    before any solve. The grade measures the solved lens instead: the angle from its axis at which the
    furthest corner was seen, against that of the picture's furthest corner.
    """
    middle = np.array([(image_size_wh[0] - 1) / 2.0, (image_size_wh[1] - 1) / 2.0])
    reach = np.zeros(len(PICTURE_CORNERS))
    for view in views:
        offset = view.image_points.astype(np.float64) - middle
        # Right of the middle counts one, below it two: the order of the names.
        quarter = (offset[:, 0] > 0.0) + 2 * (offset[:, 1] > 0.0)
        np.maximum.at(reach, quarter, np.hypot(offset[:, 0], offset[:, 1]) / np.hypot(*middle))
    return reach


def usable_for(view: BoardView, model: str) -> bool:
    """Whether a lens model's solver can use a view: corners enough for it (``MIN_CORNERS``) that span the
    board's plane, and for the fisheye solver ``_FISHEYE_OFF_LINE`` of them or more off the row or column of
    the board that holds most."""
    if view.corners < MIN_CORNERS[model] or not view.spans_plane:
        return False
    if model != FISHEYE:
        return True
    # Board points are multiples of the square's side, so rounded they fall into the board's rows and columns.
    board = np.round(view.object_points[:, :2].astype(np.float64), 6)
    most = max(int(np.unique(board[:, axis], return_counts=True)[1].max()) for axis in (0, 1))
    return view.corners - most >= _FISHEYE_OFF_LINE


def _board_reach(view: BoardView) -> tuple[np.ndarray, float]:
    """The middle of the corners a view shows, on the board, and their root-mean-square distance from it."""
    board = view.object_points.astype(np.float64)
    middle = board.mean(axis=0)
    return middle, float(np.sqrt(np.square(board - middle).sum(axis=1).mean()))


def _foreshortening(view: BoardView) -> np.ndarray:
    """How one view foreshortens the board: the relative change in depth across the corners it shows, along
    each axis of the board.

    It is the projective part of the view's own board-to-picture homography, so it needs no camera matrix,
    and it is zero for a board seen flat-on wherever in the picture and however far it is. A picture bent by
    a fisheye lens is no homography of the board: there ``_posed_foreshortening`` gives the same figure.
    """
    board = view.object_points[:, :2].astype(np.float64)
    picture = view.image_points.astype(np.float64)
    # Both are centred and brought to unit size, which leaves the projective part alone and keeps the fit
    # well conditioned whatever the board's size in meters and the picture's in pixels. The floor keeps
    # corners that all fell on one pixel from dividing by nothing.
    board = board - board.mean(axis=0)
    board = board / np.sqrt(np.square(board).sum(axis=1).mean())
    picture = (picture - picture.mean(axis=0)) / max(float(picture.std()), np.finfo(float).tiny)
    # picture = (A board + b) / (1 + p . board), made linear in A, b and p by multiplying out.
    ones, zeros = np.ones((len(board), 1)), np.zeros((len(board), 3))
    design = np.vstack(
        [
            np.hstack([board, ones, zeros, -picture[:, :1] * board]),
            np.hstack([zeros, board, ones, -picture[:, 1:] * board]),
        ]
    )
    solution, *_ = np.linalg.lstsq(design, np.concatenate([picture[:, 0], picture[:, 1]]), rcond=None)
    return solution[6:]


def _posed_foreshortening(view: BoardView, pose: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The figure ``_foreshortening`` reads from a view's corners, from the view's solved pose instead.

    Depth along the optical axis is what it measures under either lens model: a board square to that axis
    says nothing of the focal length wherever it is in the picture, through a fisheye as through a pinhole.
    """
    rotation, _ = cv2.Rodrigues(np.asarray(pose[0], dtype=np.float64).reshape(3, 1))
    middle, reach = _board_reach(view)
    depth = float(rotation[2] @ middle + np.asarray(pose[1], dtype=np.float64).reshape(3)[2])
    # The board's two axes each climb away from the camera by the third row of the rotation.
    return reach * rotation[2, :2] / depth


def _spread_about_second_axis(vectors: np.ndarray) -> float:
    """The root-mean-square spread of some vectors about their second principal axis; 0 for a single one."""
    spread = np.linalg.svd(vectors - vectors.mean(axis=0), compute_uv=False)
    # A single vector has one spread only, and nothing to differ from about a second axis.
    return float(np.append(spread, 0.0)[1] / np.sqrt(len(vectors)))


def tilt_spread(views: Sequence[BoardView]) -> float:
    """How much the views differ in tilt, about the axis they differ least about; 0 for copies of one view.

    Each view's ``_foreshortening`` is a vector along the board's two axes, and this is the root-mean-square
    spread of those vectors about their second principal axis: views tilted one way only leave it near
    zero. Because it is read from the corners alone, it stands whatever the solve made of them. A
    strongly distorted lens bends a flat-on board into some apparent tilt (0.03 to 0.04 was measured at a
    first radial coefficient of -0.3), so a figure above zero is no proof that the views pin the camera, and
    through a fisheye lens it says nothing: a fisheye solve measures its poses (``posed_tilt_spread``).
    """
    return _spread_about_second_axis(np.stack([_foreshortening(view) for view in views]))


def posed_tilt_spread(views: Sequence[BoardView], poses: Sequence[tuple[np.ndarray, np.ndarray]]) -> float:
    """``tilt_spread`` from the views' solved poses (rotation vector, translation), for a lens that bends
    the picture too far for the corners alone to show tilt. It rests on the solve it judges: views that are
    all square to the camera solve to poses that are, whatever focal length the solve settled on."""
    return _spread_about_second_axis(
        np.stack([_posed_foreshortening(view, pose) for view, pose in zip(views, poses, strict=True)])
    )


def _focal_uncertainty(
    views: Sequence[BoardView], camera: Intrinsics, poses: Sequence[tuple[np.ndarray, np.ndarray]]
) -> float | None:
    """The relative standard deviation of the solved focal lengths, the larger of the two; None when the views
    do not determine the camera at all.

    It is the usual least-squares estimate: the reprojection error's variance spread through the inverse of
    the normal matrix of the camera's parameters, each view's pose having taken its own share first. OpenCV's
    ``calibrateCameraExtended`` reports the same figure where the views pin the camera and not where they
    fail to: it inverts by a truncated SVD, which drops the very direction left loose. For a flat-on board
    slid about under a lens with a first radial coefficient of -0.3 it read under 0.1% with the focal length
    30% off (OpenCV 4.12), where this reads several hundred percent or None, so the figure is worked out
    here. OpenCV's fisheye solver reports no uncertainty at all; the same estimate serves it. Measured on
    143 synthetic fisheye takes, each solved 30 times with only its 0.3 px corner noise redrawn: the focal
    length's real scatter was 0.68 to 1.36 of this figure (median 1.01), over figures from 0.02% to 1.5%.
    """
    unknowns = 4 + len(camera.dist)
    normal = np.zeros((unknowns, unknowns))
    squared_error, residuals = 0.0, 0
    for view, (rvec, tvec) in zip(views, poses, strict=True):
        projected, pose, parameters = posed_projection(view.object_points, rvec, tvec, camera)
        # A solve that ran away to numbers that are not finite has no uncertainty to speak of.
        if not (np.all(np.isfinite(pose)) and np.all(np.isfinite(parameters))):
            return None
        error = view.image_points.astype(np.float64) - projected
        squared_error += float(np.square(error).sum())
        residuals += error.size
        # A view's pose is solved with the camera, so what the view says about the camera is what is left
        # once its pose is eliminated. Slopes that are finite and absurd overflow here, which is judged
        # below and not warned about.
        with np.errstate(over="ignore", invalid="ignore"):
            shared = parameters.T @ pose
            normal += parameters.T @ parameters - shared @ np.linalg.pinv(pose.T @ pose) @ shared.T
    freedom = residuals - unknowns - 6 * len(views)
    # Without spare corners there is no error left over to estimate from.
    if freedom <= 0:
        return None
    # What is left for a parameter once the poses have taken their share is its diagonal entry here. Zero
    # says the views do not move with it at all; below zero, that the elimination lost its footing on a fit
    # that ran away (-5 was seen beside entries of 20). Neither is an uncertainty. Do not scale by such an
    # entry: on flat-on boards slid about under a fisheye lens that overflowed, and the eigensolver raised,
    # in 10 of 420 synthetic takes.
    diagonal = np.diag(normal)
    if not (np.all(np.isfinite(normal)) and np.all(diagonal > 0.0)):
        return None
    # Scaled to a unit diagonal first: a focal length in pixels and a distortion coefficient near zero differ
    # by orders of magnitude, which would otherwise pass for a singular matrix.
    scale = np.sqrt(diagonal)
    values, vectors = np.linalg.eigh(normal / np.outer(scale, scale))
    if values[0] < _SINGULAR:
        return None
    # The focal lengths are the first two parameters; their variances are those rows of the inverse.
    variance = np.square(vectors[:2]) @ (1.0 / values) / np.square(scale[:2]) * squared_error / freedom
    return float(np.max(np.sqrt(variance) / np.abs([camera.K[0, 0], camera.K[1, 1]])))


def _pinhole_run(
    views: Sequence[BoardView], size: tuple[int, int], start: np.ndarray | None = None
) -> _Solved | None:
    """One run of OpenCV's radial-tangential solver over ``views``, from its own start or from a camera
    matrix: RMS, matrix, coefficients and each view's pose; None for a run that raised or came back with
    numbers no camera has."""
    object_points = [view.object_points.reshape(-1, 1, 3).astype(np.float32) for view in views]
    image_points = [view.image_points.reshape(-1, 1, 2).astype(np.float32) for view in views]
    try:
        if start is None:
            fit = cv2.calibrateCamera(object_points, image_points, size, None, None)
        else:
            # Copies: the solver writes its answer into what it is given.
            fit = cv2.calibrateCamera(
                object_points, image_points, size, start.copy(), np.zeros(5), flags=cv2.CALIB_USE_INTRINSIC_GUESS
            )
    except cv2.error:
        # OpenCV's own text names source files and is no use to an operator.
        return None
    rms, K, dist = fit[:3]
    sound = (
        np.isfinite(rms) and np.all(np.isfinite(K)) and np.all(np.isfinite(dist)) and min(K[0, 0], K[1, 1]) > 0.0
    )
    return fit if sound else None


def _solve_pinhole(views: Sequence[BoardView], size: tuple[int, int]) -> _Solved | None:
    """OpenCV's radial-tangential solve over ``views``, from its own start and from a ladder of focal
    lengths: the best fit's RMS, matrix, coefficients and each view's pose; None when no start gets anywhere.

    OpenCV's own start is kept unless a ladder start fits clearly better (``_PINHOLE_GAIN``), so a take it
    solves right is left as it solves it.
    """
    best = _pinhole_run(views, size)
    # With no fit of OpenCV's own to better, any fit will do.
    bar = math.inf if best is None else (1.0 - _PINHOLE_GAIN) * best[0]
    centre = ((size[0] - 1) / 2.0, (size[1] - 1) / 2.0)
    for step in _PINHOLE_FOCAL_LADDER:
        focal = step * max(size)
        fit = _pinhole_run(
            views, size, np.array([[focal, 0.0, centre[0]], [0.0, focal, centre[1]], [0.0, 0.0, 1.0]])
        )
        # Once one start has cleared the bar, another has only to fit better than it.
        if fit is not None and fit[0] < bar:
            best, bar = fit, fit[0]
    return best


def _fisheye_starts(views: Sequence[BoardView], size: tuple[int, int]) -> Iterator[np.ndarray]:
    """Camera matrices to start the fisheye solver from, the likeliest first, made as they are asked for."""
    half_side = max(size) / 2.0
    centre = ((size[0] - 1) / 2.0, (size[1] - 1) / 2.0)
    ladder = [
        np.array([[step * half_side, 0.0, centre[0]], [0.0, step * half_side, centre[1]], [0.0, 0.0, 1.0]])
        for step in _FISHEYE_FOCAL_LADDER
    ]
    yield ladder[0]
    # The radial-tangential solve of the same views knows where the principal point is, which the ladder
    # does not; for a very wide lens its focal length is poor, so it comes second. It is worth its time
    # only when the first start was not enough, and one run of it is enough for a place to start from.
    pinhole = _pinhole_run(views, size)
    if pinhole is not None:
        yield np.array(
            [[pinhole[1][0, 0], 0.0, pinhole[1][0, 2]], [0.0, pinhole[1][1, 1], pinhole[1][1, 2]], [0.0, 0.0, 1.0]]
        )
    yield from ladder[1:]


def _fisheye_stage(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    size: tuple[int, int],
    K: np.ndarray,
    dist: np.ndarray,
    flags: int,
) -> _Solved | None:
    """One run of OpenCV's fisheye solver from a camera matrix and coefficients; None for a run that raised
    or came back with numbers no camera has."""
    try:
        # Copies: the solver writes its answer into what it is given.
        rms, K, dist, rvecs, tvecs = cv2.fisheye.calibrate(
            object_points, image_points, size, K.copy(), dist.copy(), flags=flags, criteria=_FISHEYE_CRITERIA
        )
    except cv2.error:
        return None
    sound = (
        np.isfinite(rms) and np.all(np.isfinite(K)) and np.all(np.isfinite(dist)) and min(K[0, 0], K[1, 1]) > 0.0
    )
    return (float(rms), K, dist, rvecs, tvecs) if sound else None


def _solve_fisheye(views: Sequence[BoardView], size: tuple[int, int]) -> tuple[_Solved | None, _Solved | None]:
    """OpenCV's fisheye solve over ``views``, from several starts in two stages each. Returns the best fit
    (RMS, matrix, coefficients and each view's pose), None when no start got through both stages, and the
    best fit of a first stage alone, None when no start got through that either.

    A few wild views stop the second stage from every start, and the first from most; the first stage's fit
    still poses every view, and shows which they are.
    """
    # This solver takes each view's points as one row, where the radial-tangential one takes a column.
    object_points = [view.object_points.reshape(1, -1, 3).astype(np.float64) for view in views]
    image_points = [view.image_points.reshape(1, -1, 2).astype(np.float64) for view in views]
    best = rough = None
    for start in _fisheye_starts(views, size):
        # The last two coefficients are held at zero until the first two have found the lens's shape.
        first = _fisheye_stage(object_points, image_points, size, start, np.zeros(4), _FISHEYE_FIRST_STAGE)
        if first is None:
            continue
        if rough is None or first[0] < rough[0]:
            rough = first
        fit = _fisheye_stage(object_points, image_points, size, first[1], first[2], _FISHEYE_FLAGS)
        if fit is None:
            continue
        if best is None or fit[0] < best[0]:
            best = fit
        if best[0] < _FISHEYE_GOOD_RMS_PX:
            break
    return best, rough


def _calibrate(views: Sequence[BoardView], size: tuple[int, int], model: str) -> _Fit:
    """One solve over ``views`` under a lens model, with each view's own error and the focal uncertainty."""
    complete = True
    if model == FISHEYE:
        solved, rough = _solve_fisheye(views, size)
        # No start got through both stages: what the first stage made of the views is all there is.
        if solved is None:
            solved, complete = rough, False
    else:
        solved = _solve_pinhole(views, size)
    if solved is None:
        raise CalibrationError(_UNSOLVED)
    rms, K, dist, rvecs, tvecs = solved
    camera = Intrinsics(
        np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64).reshape(-1), size, {}, model
    )
    poses = [(np.asarray(rvec).reshape(3), np.asarray(tvec).reshape(3)) for rvec, tvec in zip(rvecs, tvecs)]
    per_view = []
    for view, (rvec, tvec) in zip(views, poses):
        # Measured as the solver measured it, every corner counted wherever the model puts it.
        residual = (
            view.image_points.astype(np.float64) - posed_projection(view.object_points, rvec, tvec, camera)[0]
        )
        per_view.append(float(np.linalg.norm(residual) / np.sqrt(len(residual))))
    return _Fit(float(rms), camera, poses, per_view, _focal_uncertainty(views, camera, poses), complete)


def _largest_field_angle_deg(views: Sequence[BoardView], camera: Intrinsics) -> float | None:
    """The furthest from the optical axis that a corner of the views looks under the solved camera, in
    degrees; None when the camera gives none of them a direction."""
    angles = np.concatenate([field_angle_deg(view.image_points, camera) for view in views])
    angles = angles[np.isfinite(angles)]
    return float(angles.max()) if angles.size else None


def solve_intrinsics(
    views: Sequence[BoardView],
    image_size_wh: tuple[int, int],
    spec: BoardSpec,
    *,
    model: str = PINHOLE,
    outlier_threshold_px: float = 1.5,
) -> dict[str, Any]:
    """Solve a camera's intrinsics from board views; returns the record an intrinsics file stores.

    ``model`` is the lens model solved for, ``files.PINHOLE`` or ``files.FISHEYE``. A view is used when its
    model's solver can use it (``usable_for``). A view whose own RMS after a solve exceeds ``max(2 * median,
    outlier_threshold_px)`` is dropped and the camera solved again: once under the pinhole model, and under
    the fisheye one until the views left agree, ``_OUTLIER_ROUNDS`` times at most. Fewer than the model's
    ``MIN_VIEWS`` usable views, before that or after its first pass, is a ``CalibrationError``.

    Beside the solve, the record says how well the views used pin it, for ``grading``: ``corner_coverage``
    (see ``corner_coverage``), ``tilt_spread`` (``tilt_spread`` for the pinhole model, ``posed_tilt_spread``
    for the fisheye one), ``focal_uncertainty``, the relative standard deviation of the focal lengths, None
    when the views do not determine the camera at all, ``max_field_angle_deg``, how far from the optical
    axis the furthest corner used was seen, beyond which the model is an extrapolation,
    ``picture_corner_angle_deg``, that angle for the picture's own furthest corner, None when the model
    gives a corner of the picture no direction, and ``field_limit_deg``, how far from the axis the model
    describes a lens at all (``camera_model.field_limit_deg``): at 90 degrees a corner without a direction
    lies past what the model can describe, and under 90 the model's curve turns short of it.
    """
    # Chosen by the caller's code, not typed by an operator, so a wrong one is a plain error.
    if model not in MIN_VIEWS:
        raise ValueError(f"model must be {PINHOLE} or {FISHEYE}")
    size = (int(image_size_wh[0]), int(image_size_wh[1]))
    least = MIN_VIEWS[model]
    # A view whose corners lie along one line has no homography, and would wreck the first solve; one with
    # too few corners for the model's solver stops it outright.
    usable = [view for view in views if usable_for(view, model)]
    skipped = len(views) - len(usable)
    if len(usable) < least:
        raise CalibrationError(
            f"Only {len(usable)} usable views of the board were found and at least {least} are needed. "
            "Record again, showing the board for longer and from more angles."
        )
    kept = usable
    fit = _calibrate(kept, size, model)
    for dropped_before in range(_OUTLIER_ROUNDS[model]):
        # The median scales the limit to this camera; the floor keeps a tight solve from dropping good views.
        limit = max(2.0 * float(np.median(fit.per_view)), outlier_threshold_px)
        agreeing = [view for view, error in zip(kept, fit.per_view) if error <= limit]
        if len(agreeing) == len(kept):
            break
        if len(agreeing) < least:
            # A later pass is there to drop a wild view the pass before could not see. Where the views left
            # agree on nothing, as those of a board held flat-on do, it would peel them away one pass after
            # another: the solve then stands as the first pass left it, for the grade to judge.
            if dropped_before:
                break
            raise CalibrationError(
                f"Only {len(agreeing)} views agreed with each other and at least {least} are needed. "
                "Record again, moving slowly so the board stays sharp."
            )
        kept = agreeing
        fit = _calibrate(kept, size, model)
    # A fit that stopped at its first stage has told which views to drop, and is no camera to hand on.
    if not fit.complete:
        raise CalibrationError(_UNSOLVED)
    removed = len(usable) - len(kept)

    # Through a fisheye lens the corners alone do not show tilt, so the solve's own poses are measured.
    tilt = posed_tilt_spread(kept, fit.poses) if model == FISHEYE else tilt_spread(kept)
    return {
        "model": model,
        "distortion_model": DISTORTION_NAMES[model],
        "image_size_wh": list(size),
        **spec.to_record(),
        "max_corners_per_view": spec.max_corners,
        "num_views_used": len(kept),
        "num_views_skipped": skipped,
        "num_views_outlier_removed": removed,
        "rms_calibrate_camera": fit.rms,
        "per_image_rms_px": [
            {"frame": view.frame, "rms_px": error, "n_corners": view.corners}
            for view, error in zip(kept, fit.per_view)
        ],
        # Measured over the views the solve kept, which are the ones it rests on.
        "corner_coverage": corner_coverage(kept, size),
        "tilt_spread": tilt,
        "focal_uncertainty": fit.focal_uncertainty,
        "max_field_angle_deg": _largest_field_angle_deg(kept, fit.camera),
        "picture_corner_angle_deg": picture_corner_angle_deg(fit.camera),
        "field_limit_deg": field_limit_deg(fit.camera),
        "K": fit.camera.K.tolist(),
        "dist_coeffs": fit.camera.dist.tolist(),
    }
