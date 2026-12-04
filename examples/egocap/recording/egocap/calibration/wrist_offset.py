# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The controller-to-glove wrist offset: the fixed transform from a tracked PICO controller worn at the wrist
to the glove's wrist frame, and the fit that finds it from fingertips clicked in head-camera frames.

Everything here is math on plain arrays, with every pose in forward-left-up world axes (see ``frames``).
Choosing the frames of a take, the overlay a browser draws and the live recording guide are in ``hand_view``.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from egocap.calibration import provenance
from egocap.calibration.camera_model import project
from egocap.calibration.files import (
    OPENXR_POSES,
    POSE_SOURCE_KEY,
    WRIST_OFFSETS,
    CalibrationFileError,
    Intrinsics,
    refuse_newer_layout,
)
from egocap.calibration.frames import R_FLU_FROM_OPENXR, euler_pose, homogeneous, invert_pose

_LOG = logging.getLogger("isaaccapture.egocap.wrist_offset")

SIDES = ("left", "right")

#: Slots of each finger's joints in the recorded skeleton, from the palm out to the tip; slot 0 is the wrist.
FINGER_SLOTS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8, 9),
    "middle": (10, 11, 12, 13, 14),
    "ring": (15, 16, 17, 18, 19),
    "little": (20, 21, 22, 23, 24),
}
FINGERS = tuple(FINGER_SLOTS)
#: The fingertip slot of each finger, in the order of ``FINGERS``.
TIP_SLOTS = tuple(slots[-1] for slots in FINGER_SLOTS.values())
#: Joint slot pairs to join with a line when drawing the skeleton.
BONES = tuple(bone for slots in FINGER_SLOTS.values() for bone in zip((0, *slots[:-1]), slots))
JOINT_COUNT = 1 + sum(len(slots) for slots in FINGER_SLOTS.values())

#: The turn (fixed-axis xyz Euler, degrees) from the offset controller frame to the hand frame that readers of
#: the saved file treat as the wrist. A convention shared with those readers and the same for both hands.
CORR_DEG = (0.0, -90.0, 0.0)
_CORR = euler_pose(*CORR_DEG)

# The recorder stores the skeleton relative to the wrist joint and re-oriented from the OpenXR hand-joint axes
# (x, y, z) to (-y, -x, -z): +Z runs from the wrist toward the fingers, +X points out of the palm and +Y to the
# left of a palm-down hand (the little-finger side of a left hand, the thumb side of a right one). These
# half and quarter turns seat that skeleton in the wrist frame. The left pair undoes the re-orientation, so the
# left wrist frame has the OpenXR wrist joint's axes, and the right mirrors the Z turn; for both hands wrist X
# points to the thumb side and wrist Z back along the forearm. They are conventions, not measurements.
_SKELETON_FLIP = euler_pose(0.0, 180.0, 0.0)
_SKELETON_Z_TURN_DEG = {"left": 90.0, "right": -90.0}
#: The recorded skeleton's frame expressed in the wrist frame, per hand.
SKELETON_IN_WRIST = {
    side: euler_pose(0.0, 0.0, turn) @ _SKELETON_FLIP for side, turn in _SKELETON_Z_TURN_DEG.items()
}

#: How a controller is taken to be worn before any fit: where a hand with no installed offsets starts, the
#: same for both hands. It is the untouched controller frame turned half a turn about the back-of-hand normal:
#: the controller points back along the forearm (the fingers run along the OpenXR aim pose's +Z, away from the
#: pointing ray) with its top toward the little-finger side (the thumb side along the aim pose's -Y), and the
#: two hands mirror one another. Under it a hand held palm down is drawn with its fingers and its thumb the
#: right way round, and no closer than that: a real mount also tilts by some tens of degrees, which only a
#: fit finds. It says how a hand is first drawn; a fit from many starts does not rest on it.
NOMINAL_START_ROT_DEG = (0.0, 180.0, 0.0)

#: The quarter turns that carry a drawn hand from any way round to any other, as turns of the wrist frame
#: about its own axes (fixed-axis xyz Euler, degrees): ``roll`` about the hand's length, ``swing`` end over
#: end about the axis across the palm.
QUARTER_TURNS = {"roll": (0.0, 0.0, 90.0), "swing": (90.0, 0.0, 0.0)}

# The fit's limits. The translation bound keeps the hand from being pushed into the camera plane, where a
# fingertip's pixel runs off to infinity. It is measured from the controller pose's own origin, so a mounting
# that puts the wrist further out is not fitted: the fit stops on the bound and its result says so.
_ROTATION_BOUND_DEG = 180.0
#: How far along each controller axis, in meters, a fitted wrist origin can lie from the controller's origin.
#: Wide enough that a controller worn on a bracket well up the forearm is still fitted.
TRANSLATION_BOUND_M = 0.20
_BOUNDS = np.array([_ROTATION_BOUND_DEG] * 3 + [TRANSLATION_BOUND_M] * 3)
#: A fitted shift this near the bound, in meters, is on it: the solver keeps every unknown just inside.
_ON_BOUND_M = 1e-6
#: The size of a typical change in each unknown, which is what makes degrees and meters comparable steps.
_STEP_SCALE = np.array([60.0, 60.0, 60.0, 0.1, 0.1, 0.1])
#: Pixel error beyond which a click counts as an outlier and pulls on the fit only linearly.
_OUTLIER_SCALE_PX = 50.0
#: How many times one start may evaluate the residuals before it is taken as it stands.
_MAX_EVALUATIONS = 400
#: What a fingertip the camera cannot place during the fit (behind it, or past its lens model's reach)
#: contributes in place of a pixel error.
_NO_PIXEL_RESIDUAL_PX = 1e4
#: Fewer clicks than this cannot pin down a hand's six unknowns.
_MIN_CLICKS = 3
#: How far apart in rotation, in degrees, two fitted wrists are before they count as two answers. Starts that
#: stop short of the same answer end within a few degrees of it; a hand the wrong way round is a quarter turn
#: or more away.
_DISTINCT_DEG = 30.0
#: A second answer whose error is within this many times the chosen one's explains the clicks as well.
_INDISTINCT_RATIO = 1.5

#: The fingertips of an open adult hand in the wrist frame, thumb to little finger, in meters: where the
#: uncertainty of a fitted offset is measured. Only how far they lie from the wrist, and that they are not in
#: a line, matters.
_OPEN_HAND_TIPS_M = np.array(
    [[0.10, 0.0, -0.08], [0.05, 0.0, -0.17], [0.005, 0.0, -0.19], [-0.03, 0.0, -0.175], [-0.065, 0.0, -0.145]]
)
#: What an uncertainty past any use is reported as, in meters: the clicks leave some direction free.
UNPINNED_M = 1.0
#: The step, in radians and in meters, over which the fingertips' pixels are taken to move in a straight line.
_SENSITIVITY_STEP = 1e-5
#: A direction the clicks hold this many times more weakly than their best-held one is not held at all.
_FREE_DIRECTION = 1e-12

#: How many times at most a fit is repeated with labelled frames left out (``_held_out``). With more frames
#: than this they are left out several at a time, so the check costs the same however many are labelled.
_MAX_HOLD_OUTS = 12
#: The least distance from the camera a wrist is taken to lie at when distances are compared, in meters:
#: nearer than any hand in view, and it keeps the comparison of the farthest with the nearest finite.
_NEAREST_M = 1e-3
#: What a hold-out that cannot be made is reported as, in pixels: clicks on one frame have nothing to leave out.
NOT_HELD_OUT_PX = math.inf

#: A click: the sample's index, the hand, the finger's index in ``FINGERS``, and the true pixel ``u, v``.
Click = tuple[int, str, int, float, float]
#: What identifies a click across optimisations: sample index, hand, finger index.
ClickKey = tuple[int, str, int]

_NOTE = (
    "Controller-to-wrist offsets solved by least squares on the pixel distance between projected glove "
    "fingertips and operator clicks in head-camera frames; per hand, T_world_wrist = T_world_controller @ "
    "inv([R|t]) @ R_corr, where R and t are that hand's pico rotation and translation entries and R_corr is "
    "the fixed-axis xyz Euler turn in its corr entry. T_world_controller is the recorded controller aim pose "
    "re-expressed from OpenXR axes (X right, Y up, Z back) in X-forward, Y-left, Z-up axes, in meters: "
    f"R_flu = C @ R_openxr @ C^T and t_flu = C @ t_openxr with C = {R_FLU_FROM_OPENXR.astype(int).tolist()}. "
    "T_world_wrist is then in the same forward-left-up world axes."
)


@dataclass(frozen=True)
class WristOffset:
    """One hand's offset, the six numbers a fit solves for; the default is the zero offset, under which the
    wrist frame is the controller's own turned by the correction alone."""

    #: Turn of the hand about its wrist origin: fixed-axis xyz Euler angles in degrees.
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Where the controller's origin lies from the wrist origin, along the controller's axes, in meters: the
    #: wrist origin is at minus this (``wrist_in_controller``).
    trans_m: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class HandSample:
    """One head-camera frame of a take and what was tracked at its time, in forward-left-up world axes."""

    frame_index: int
    #: The head camera as it delivered this frame: its lens model, and its matrix at the frame's size.
    intrinsics: Intrinsics
    #: Maps a world point into the camera's optical frame.
    T_camera_world: np.ndarray
    #: Hand -> the 4x4 pose of its controller in the world.
    controller_world: Mapping[str, np.ndarray]
    #: Hand -> its (25, 4, 4) recorded skeleton, relative to the wrist.
    hand_local: Mapping[str, np.ndarray]
    #: Hand -> whether the glove delivered a pose for this frame.
    hand_valid: Mapping[str, bool]


@dataclass(frozen=True)
class FitResult:
    """A hand's fitted offset and how well it explains the clicks it was fitted to."""

    offset: WristOffset
    #: Unweighted pixel distance between each clicked fingertip and its projection, as a root mean square.
    rms_px: float
    n_clicks: int
    #: How many sampled frames the clicks the fit used lie on.
    n_frames: int = 0
    #: Whether the fit stopped on ``TRANSLATION_BOUND_M``. The wrist may then lie further from the controller
    #: than is fitted, and the offset is the nearest one allowed, not a solution to trust.
    at_translation_limit: bool = False
    #: Whether a fit from many starts found a wrist turned another way that explains the clicks as well: the
    #: clicks do not say which of the two the hand is, and the offset is one of them, not a solution to trust.
    ambiguous: bool = False
    #: How far the fingertips of an open hand may lie from where this offset puts them, in meters, as one
    #: standard deviation: how loosely the clicks hold the offset (``_fingertip_sigma_m``). ``UNPINNED_M``
    #: when they leave a direction free. A low error says the clicks are matched, not that they pin the hand.
    fingertip_sigma_m: float = 0.0
    #: How differently the frames the fit used show the hand turned, in degrees: the root-mean-square angle of
    #: its orientations in the camera from their mean (``_view_spread``). Frames of one pose give a few degrees.
    view_turn_deg: float = 0.0
    #: How differently they show it near and far: its largest distance from the camera over its smallest.
    view_distance_ratio: float = 1.0
    #: How far off the fit predicts the clicks of frames it was not given, in pixels: the root-mean-square
    #: error of every click as a fit of the other frames predicts it (``_held_out``). ``NOT_HELD_OUT_PX`` when
    #: no frame can be left out. Unlike ``fingertip_sigma_m`` it assumes nothing of how far off clicks are.
    held_out_px: float = 0.0
    #: The sample index of the frame the other frames agree with least; None when none was left out.
    held_out_frame: int | None = None


def wrist_in_controller(offset: WristOffset) -> np.ndarray:
    """The wrist frame in the controller frame: ``T_world_wrist = T_world_controller @ wrist_in_controller``.

    The rotation comes last, at the wrist origin, so it turns the hand in place; the translation puts that
    origin at minus ``trans_m`` along the controller's axes.
    """
    shift = homogeneous(np.eye(3), -np.asarray(offset.trans_m, dtype=np.float64))
    return shift @ _CORR @ euler_pose(*offset.rot_deg)


def offset_from_wrist_in_controller(pose: np.ndarray) -> WristOffset:
    """The offset whose ``wrist_in_controller`` is ``pose``, with the canonical Euler angles of its rotation."""
    turn = Rotation.from_matrix(_CORR[:3, :3].T @ pose[:3, :3])
    # At a quarter turn about Y the angles are not unique. Any of them is the same wrist, so the warning
    # scipy gives there would only alarm.
    angles = turn.as_euler("xyz", degrees=True, suppress_warnings=True)
    return WristOffset(rot_deg=tuple(float(a) for a in angles), trans_m=tuple(float(-v) for v in pose[:3, 3]))


def export_offset(offset: WristOffset) -> tuple[np.ndarray, np.ndarray]:
    """The rotation ``R`` and translation ``t`` the saved file carries for an offset.

    Readers of the file rebuild the wrist as ``T_world_wrist = T_world_controller @ inv([R | t]) @ CORR``.
    """
    exported = invert_pose(wrist_in_controller(offset) @ invert_pose(_CORR))
    return exported[:3, :3], exported[:3, 3]


def offset_from_export(rotation: np.ndarray, translation: np.ndarray) -> WristOffset:
    """The offset an exported rotation and translation stand for, whatever tool produced them."""
    return offset_from_wrist_in_controller(invert_pose(homogeneous(rotation, translation)) @ _CORR)


def joints_in_wrist(side: str, hand_local: np.ndarray) -> np.ndarray:
    """Positions (25, 3) of a recorded skeleton's joints in the wrist frame; NaN for a joint the glove left out."""
    local = np.asarray(hand_local, dtype=np.float64)
    positions = local[:, :3, 3] @ SKELETON_IN_WRIST[side][:3, :3].T
    # The recorder zeroes the whole matrix of a joint it has no pose for; that is not a joint at the wrist.
    positions[~np.isclose(local[:, 3, 3], 1.0)] = np.nan
    return positions


def fingers_run_outward(hand_local: np.ndarray) -> bool | None:
    """Whether every finger's joints in a recorded skeleton lie successively further from the wrist; None for
    a skeleton with a joint missing, which cannot be judged.

    True of a hand in most poses: only a finger curled far back on itself brings a joint nearer the wrist
    than the one before it. A skeleton whose joints arrive in another order than ``FINGER_SLOTS`` assumes
    breaks it in every pose, where one finger's tip is followed by the next finger's first joint.
    """
    local = np.asarray(hand_local, dtype=np.float64)
    # The recorder zeroes the whole matrix of a joint it has no pose for.
    if not np.isclose(local[:, 3, 3], 1.0).all():
        return None
    # The skeleton is relative to the wrist joint, so a joint's distance from the wrist is its own length.
    reach = np.linalg.norm(local[:, :3, 3], axis=1)
    return all(bool(np.all(np.diff(reach[list(slots)]) > 0.0)) for slots in FINGER_SLOTS.values())


def joints_px(sample: HandSample, side: str, offset: WristOffset) -> np.ndarray:
    """Pixels (25, 2) of a hand's joints in a sample under an offset; NaN where a joint has no pixel."""
    camera_from_wrist = sample.T_camera_world @ sample.controller_world[side] @ wrist_in_controller(offset)
    joints = joints_in_wrist(side, sample.hand_local[side])
    return project(joints @ camera_from_wrist[:3, :3].T + camera_from_wrist[:3, 3], sample.intrinsics)


def nominal_start() -> WristOffset:
    """The offset a hand with no installed offsets starts from: the nominal mounting of a controller on a
    glove (``NOMINAL_START_ROT_DEG``), the same for either hand, with the wrist origin at the controller's."""
    return WristOffset(rot_deg=NOMINAL_START_ROT_DEG)


def turned(offset: WristOffset, about: str) -> WristOffset:
    """An offset with its hand turned in place by one of ``QUARTER_TURNS``; the wrist origin stays put."""
    return offset_from_wrist_in_controller(wrist_in_controller(offset) @ euler_pose(*QUARTER_TURNS[about]))


def _axis_aligned_rotations() -> tuple[np.ndarray, ...]:
    """Every rotation that maps the coordinate axes onto one another: the signed permutations that are proper."""
    rotations = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            matrix[range(3), order] = signs
            # Half of the signed permutations are reflections, which no mounting can produce.
            if np.linalg.det(matrix) > 0:
                rotations.append(matrix)
    return tuple(rotations)


#: Where a fit asked for many starts also starts from, so that some start is within reach of any mounting of
#: the controller.
AXIS_ALIGNED_ROTATIONS = _axis_aligned_rotations()


def _click_weights(earlier: np.ndarray) -> np.ndarray:
    """Per-click weights with mean 1, given which clicks an earlier optimisation already used.

    When both kinds are present each kind shares half the weight, so clicks piling up over many rounds never
    outvote the ones just added. A mean of 1 keeps residuals at pixel scale, where the outlier scale applies.
    """
    weights = np.ones(len(earlier))
    # With one kind only there is nothing to balance, and every click weighs the same.
    if earlier.any() and not earlier.all():
        weights[earlier] = 0.5 / earlier.sum()
        weights[~earlier] = 0.5 / (~earlier).sum()
    return weights / weights.mean()


@dataclass(frozen=True)
class _ClickSet:
    """One hand's usable clicks as arrays with a row per click, so a wrist pose is scored against all at once."""

    camera_from_controller: np.ndarray
    tip_in_wrist: np.ndarray
    clicked_px: np.ndarray
    sqrt_weight: np.ndarray
    #: The index of the sample each click lies on.
    frame: np.ndarray
    #: ``(intrinsics, rows)`` for each distinct camera: the rows it saw, projected in a single call.
    cameras: tuple[tuple[Intrinsics, np.ndarray], ...]

    def rows(self, keep: np.ndarray) -> _ClickSet:
        """The clicks ``keep`` marks, with the weights they have here: a fit of them is this fit less the rest.

        Cut from the arrays already laid out, which costs far less than laying the clicks out again.
        """
        kept = np.flatnonzero(keep)
        # Where each kept row lands, so a camera's rows still name its own clicks.
        landed = np.cumsum(keep) - 1
        # A camera none of whose clicks are kept has nothing to project.
        cameras = tuple((camera, landed[seen[keep[seen]]]) for camera, seen in self.cameras if keep[seen].any())
        return _ClickSet(
            camera_from_controller=self.camera_from_controller[kept],
            tip_in_wrist=self.tip_in_wrist[kept],
            clicked_px=self.clicked_px[kept],
            sqrt_weight=self.sqrt_weight[kept],
            frame=self.frame[kept],
            cameras=cameras,
        )

    def pixels(self, wrist_pose: np.ndarray) -> np.ndarray:
        """Where each clicked fingertip projects when the wrist sits at ``wrist_pose`` in its controller."""
        in_controller = self.tip_in_wrist @ wrist_pose[:3, :3].T + wrist_pose[:3, 3]
        rotation, translation = self.camera_from_controller[:, :3, :3], self.camera_from_controller[:, :3, 3]
        in_camera = np.einsum("nij,nj->ni", rotation, in_controller) + translation
        pixels = np.full((len(in_camera), 2), np.nan)
        # Each camera has its own intrinsics, so each projects the rows it saw.
        for intrinsics, rows in self.cameras:
            pixels[rows] = project(in_camera[rows], intrinsics)
        return pixels

    def residuals(self, wrist_pose: np.ndarray) -> np.ndarray:
        """Weighted pixel errors, u then v per click, with a constant where a fingertip has no pixel."""
        errors = (self.pixels(wrist_pose) - self.clicked_px) * self.sqrt_weight[:, None]
        # A NaN would stop the solver; a large constant makes leaving the camera's view costly instead.
        return np.nan_to_num(errors, nan=_NO_PIXEL_RESIDUAL_PX).ravel()

    def rms_px(self, wrist_pose: np.ndarray) -> float:
        """The unweighted per-fingertip pixel error at ``wrist_pose``, as a root mean square."""
        errors = np.nan_to_num(self.pixels(wrist_pose) - self.clicked_px, nan=_NO_PIXEL_RESIDUAL_PX)
        return float(np.sqrt(2.0 * np.mean(errors**2)))


def _usable_clicks(
    samples: Sequence[HandSample], clicks: Sequence[Click], side: str, start: WristOffset | None
) -> list[Click]:
    """The clicks of ``side`` a fit can use: those on a hand whose glove gave a pose, on a fingertip the
    glove placed. A fit from the one start ``start`` also needs the fingertip to have a pixel there; a fit
    from many starts, given ``None``, does not, so that which clicks it uses never depends on where it began.
    """
    usable = []
    for click in clicks:
        sample, finger = samples[click[0]], click[2]
        # A click on a hand whose glove gave no pose in that frame points at a placeholder skeleton.
        if click[1] != side or not sample.hand_valid[side]:
            continue
        # A fingertip the glove left out has no position under any offset.
        if not np.isfinite(joints_in_wrist(side, sample.hand_local[side])[TIP_SLOTS[finger]]).all():
            continue
        # From one start, a fingertip with no pixel there gives the solver a constant to chase, not an error
        # to shrink. Among many starts those that cannot see a fingertip pay that constant and lose.
        if start is None or np.isfinite(joints_px(sample, side, start)[TIP_SLOTS[finger]]).all():
            usable.append(click)
    return usable


def _click_set(
    samples: Sequence[HandSample], clicks: Sequence[Click], side: str, earlier: Collection[ClickKey]
) -> _ClickSet:
    """Lay out one hand's clicks for scoring, weighted by which of them an earlier optimisation used."""
    cameras: dict[tuple[str, bytes, bytes], tuple[Intrinsics, list[int]]] = {}
    camera_from_controller, tips = [], []
    for row, (sample_index, _, finger, _, _) in enumerate(clicks):
        sample = samples[sample_index]
        camera_from_controller.append(sample.T_camera_world @ sample.controller_world[side])
        tips.append(joints_in_wrist(side, sample.hand_local[side])[TIP_SLOTS[finger]])
        # Samples of one take share a camera; grouping by its model and numbers lets one call project all of
        # them. The model is part of what tells cameras apart: the same numbers mean another lens under it.
        camera = sample.intrinsics
        key = (camera.model, np.asarray(camera.K).tobytes(), np.asarray(camera.dist).tobytes())
        cameras.setdefault(key, (camera, []))[1].append(row)
    used_before = np.array([tuple(click[:3]) in earlier for click in clicks])
    return _ClickSet(
        camera_from_controller=np.array(camera_from_controller),
        tip_in_wrist=np.array(tips),
        clicked_px=np.array([click[3:5] for click in clicks], dtype=np.float64),
        sqrt_weight=np.sqrt(_click_weights(used_before)),
        frame=np.array([click[0] for click in clicks]),
        cameras=tuple((camera, np.array(rows)) for camera, rows in cameras.values()),
    )


def _solve(clicks: _ClickSet, base: np.ndarray, translation: np.ndarray) -> tuple[float, np.ndarray, bool]:
    """Fit from the wrist rotation ``base``: the robust cost reached, the wrist pose that reaches it, and
    whether that pose's translation ended on its bound.

    The rotation unknowns are the Euler angles of a turn applied after ``base``, starting at zero, where
    they are well behaved. Do not solve for the offset's own angles instead: an answer across the half-turn
    bound from the start is then out of reach, and near a quarter turn about Y two of the angles merge.
    """

    def wrist_pose(unknowns: np.ndarray) -> np.ndarray:
        """The wrist in its controller for a turn after ``base`` and a translation."""
        return homogeneous(np.eye(3), -unknowns[3:]) @ base @ euler_pose(*unknowns[:3])

    # A start beyond the bound, which a file from another tool can hold, begins on the bound; a fit that
    # stays there is reported as stopped by it.
    start = np.concatenate([np.zeros(3), np.clip(translation, -TRANSLATION_BOUND_M, TRANSLATION_BOUND_M)])
    # The soft loss keeps one badly placed click, or a start that throws fingertips far off, from trapping
    # the fit the way a plain sum of squares does.
    solution = least_squares(
        lambda unknowns: clicks.residuals(wrist_pose(unknowns)),
        start,
        bounds=(-_BOUNDS, _BOUNDS),
        x_scale=_STEP_SCALE,
        loss="soft_l1",
        f_scale=_OUTLIER_SCALE_PX,
        max_nfev=_MAX_EVALUATIONS,
    )
    # A shift resting on the bound was stopped by it, and neither the cost nor the pose shows that.
    on_bound = bool(np.any(np.abs(solution.x[3:]) > TRANSLATION_BOUND_M - _ON_BOUND_M))
    return float(solution.cost), wrist_pose(solution.x), on_bound


def _rotation_apart_deg(first: np.ndarray, second: np.ndarray) -> float:
    """The angle, in degrees, of the turn between two poses' rotations."""
    cosine = (np.trace(first[:3, :3].T @ second[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _another_answer(
    clicks: _ClickSet,
    chosen: np.ndarray,
    chosen_rms_px: float,
    reached: Sequence[np.ndarray],
    click_error_px: float,
) -> bool:
    """Whether one of the wrist poses the other starts reached is another answer to the same clicks: turned
    more than ``_DISTINCT_DEG`` from the chosen one, and leaving the clicks an error that is within
    ``_INDISTINCT_RATIO`` of the chosen one's or no more than ``click_error_px``, the error that clicks placed
    with care leave by themselves."""
    as_good = max(click_error_px, _INDISTINCT_RATIO * chosen_rms_px)
    return any(
        _rotation_apart_deg(chosen, pose) > _DISTINCT_DEG and clicks.rms_px(pose) <= as_good for pose in reached
    )


def _fingertip_sigma_m(clicks: _ClickSet, pose: np.ndarray, rms_px: float, click_error_px: float) -> float:
    """How far an open hand's fingertips may lie from where the wrist pose ``pose`` puts them, as one standard
    deviation in meters: the clicks' own error carried through how firmly they hold the pose's six unknowns.

    Clicks on frames that show one pose leave the wrist free to slide along the line of sight, and fingertips
    in a line leave the hand free to roll about it; the fit's error stays small either way. To first order
    the unknowns' covariance is the clicks' variance times the inverse of ``J^T J``, ``J`` being how the
    clicked fingertips' pixels move with the unknowns. The clicks' error is taken as the larger of the fit's
    own and ``click_error_px``: a fit of a few clicks matches them better than they were placed.
    """

    def moved(change: np.ndarray) -> np.ndarray:
        """The pose turned at the wrist by a small rotation vector and shifted along the controller's axes."""
        turn = homogeneous(Rotation.from_rotvec(change[:3]).as_matrix(), np.zeros(3))
        return homogeneous(np.eye(3), change[3:]) @ pose @ turn

    def sensitivity(of: Any) -> np.ndarray:
        """How a quantity moves with each of the six unknowns, a column each, by central differences."""
        steps = _SENSITIVITY_STEP * np.eye(6)
        return np.column_stack(
            [(of(moved(step)) - of(moved(-step))) / (2.0 * _SENSITIVITY_STEP) for step in steps]
        )

    def open_hand(wrist: np.ndarray) -> np.ndarray:
        """Where an open hand's fingertips lie in the controller's axes with the wrist at a pose."""
        return (_OPEN_HAND_TIPS_M @ wrist[:3, :3].T + wrist[:3, 3]).ravel()

    # A fingertip with no pixel at the pose says nothing of how the pose moves it.
    pixels_move = np.nan_to_num(sensitivity(lambda wrist: clicks.pixels(wrist).ravel()), nan=0.0)
    held = pixels_move.T @ pixels_move
    firmness = np.linalg.eigvalsh(held)
    # A direction the clicks do not hold has no bound at all, and the inverse below would be noise.
    if firmness[0] <= _FREE_DIRECTION * firmness[-1]:
        return UNPINNED_M
    # Per axis: the errors are distances in the picture, which have two.
    variance_px = max(rms_px, click_error_px) ** 2 / 2.0
    tips_move = sensitivity(open_hand)
    spread = variance_px * np.trace(tips_move @ np.linalg.inv(held) @ tips_move.T) / len(_OPEN_HAND_TIPS_M)
    return float(min(UNPINNED_M, np.sqrt(spread)))


def _view_spread(clicks: _ClickSet, pose: np.ndarray) -> tuple[float, float]:
    """How differently the clicked frames show the hand, with the wrist at ``pose`` in its controller: how far
    its orientations in the camera lie from their mean, as a root mean square in degrees, and its largest
    distance from the camera over its smallest.

    Frames that show the hand held one way leave the offset free in some direction however many they are;
    these two say whether the frames differ, apart from how well the fit matches them.
    """
    _, first = np.unique(clicks.frame, return_index=True)
    in_camera = clicks.camera_from_controller[first] @ pose
    turns = Rotation.from_matrix(in_camera[:, :3, :3])
    from_mean = (turns.mean().inv() * turns).magnitude()
    distance = np.linalg.norm(in_camera[:, :3, 3], axis=1)
    # A wrist at the camera itself is no nearer than the floor: the ratio stays a number a reply can carry.
    nearest, farthest = (max(float(bound), _NEAREST_M) for bound in (distance.min(), distance.max()))
    return float(np.degrees(np.sqrt(np.mean(from_mean**2)))), farthest / nearest


def _held_out(clicks: _ClickSet, pose: np.ndarray) -> tuple[float, int | None]:
    """How well the fit predicts clicks it was not given, and the frame to look at first when it does not.

    Every clicked frame is predicted by a fit of the other frames' clicks; the error is the root mean square,
    in pixels, over all the clicks so predicted. A fit matches its own clicks whatever is wrong with them; a
    frame it never saw says whether the offset holds elsewhere. Each fit without some frames starts from
    ``pose``, the answer with all of them, so it is one short solve; past ``_MAX_HOLD_OUTS`` frames, every so
    many-th frame is left out together. ``NOT_HELD_OUT_PX`` and None when no frame can be left out.

    The frame named is the one the others agree with least: of the frames whose leaving out lets the rest fit
    best, the one predicted worst. Do not name the frame predicted worst of all: one frame of misplaced clicks
    bends every fit that keeps it, and a sound frame is then predicted worse than the misplaced one.
    """
    frames = np.unique(clicks.frame)
    folds = min(len(frames), _MAX_HOLD_OUTS)
    # Dealt out in turn, so the frames left out together are spread over the take, not neighbors.
    fold_of_click = np.searchsorted(frames, clicks.frame) % folds
    base, translation = homogeneous(pose[:3, :3], np.zeros(3)), -pose[:3, 3]
    squares, best_rest, suspect = 0.0, math.inf, None
    for fold in range(folds):
        left_out = fold_of_click == fold
        rest = clicks.rows(~left_out)
        # One frame alone has nothing to be predicted from, and too few clicks leave the rest free to slide.
        if len(rest.clicked_px) < _MIN_CLICKS:
            return NOT_HELD_OUT_PX, None
        _, without, _ = _solve(rest, base, translation)
        errors = {int(frame): clicks.rows(clicks.frame == frame).rms_px(without) for frame in frames[fold::folds]}
        squares += sum(error**2 * np.count_nonzero(clicks.frame == frame) for frame, error in errors.items())
        rest_rms_px = rest.rms_px(without)
        # The rest fit best without the frame that disagrees with them.
        if rest_rms_px < best_rest:
            best_rest, suspect = rest_rms_px, max(errors, key=errors.__getitem__)
    return float(np.sqrt(squares / len(clicks.clicked_px))), suspect


def optimize(
    samples: Sequence[HandSample],
    clicks: Sequence[Click],
    side: str,
    start: WristOffset,
    *,
    earlier: Collection[ClickKey] = frozenset(),
    multi_start: bool = False,
    click_error_px: float = 0.0,
) -> FitResult | None:
    """Fit one hand's offset to its clicked fingertips, or ``None`` with fewer than three usable clicks.

    ``earlier`` holds the keys of clicks an earlier optimisation already used, which then share half the
    weight. ``multi_start`` also tries every axis-aligned rotation and keeps the lowest robust cost, so the
    answer does not depend on the start: one start, the nominal mounting or an installed one the controller no
    longer sits at, can be too far from the answer in rotation to reach it. Nor do the clicks it uses: a
    fit from one start leaves out a click whose fingertip has no pixel at that start, a fit from many keeps
    it. With many starts the fit also
    says when the clicks have a second answer (``ambiguous``): another start reached a wrist turned another
    way whose error is as good: within half as much again of the chosen answer's, or within
    ``click_error_px``, what the caller takes carefully placed clicks to be off by. Do not pass the error of
    a fit that is merely acceptable there: a hand seen from one side in every frame has a second, tilted
    answer a few times the clicks' own error off, which enough clicks tell apart. A fit that the translation
    bound stopped is returned with ``at_translation_limit`` set. Every fit also says how differently its
    frames show the hand (``view_turn_deg``, ``view_distance_ratio``) and how well it predicts frames left
    out of it (``held_out_px``): what a caller needs to tell a fit that is right from one that matches.
    """
    usable = _usable_clicks(samples, clicks, side, None if multi_start else start)
    # Too few clicks leave the offset free to slide; the caller keeps the offset it had.
    if len(usable) < _MIN_CLICKS:
        return None
    scored = _click_set(samples, usable, side, earlier)
    turns = [euler_pose(*start.rot_deg)]
    # The controller can be strapped on any way round, and some axis-aligned turn is near every way.
    if multi_start:
        turns += [homogeneous(rotation, np.zeros(3)) for rotation in AXIS_ALIGNED_ROTATIONS]
    translation = np.asarray(start.trans_m, dtype=np.float64)
    # Every start scores the same clicks with the same weights, so their costs compare directly.
    fits = [_solve(scored, _CORR @ turn, translation) for turn in turns]
    _, pose, on_bound = min(fits, key=lambda fit: fit[0])
    rms_px = scored.rms_px(pose)
    view_turn_deg, view_distance_ratio = _view_spread(scored, pose)
    held_out_px, held_out_frame = _held_out(scored, pose)
    result = FitResult(
        offset=offset_from_wrist_in_controller(pose),
        rms_px=rms_px,
        n_clicks=len(usable),
        n_frames=len({click[0] for click in usable}),
        at_translation_limit=on_bound,
        # A few clicks, or one pose seen in every frame, are matched by the hand turned another way too.
        ambiguous=_another_answer(scored, pose, rms_px, [fit[1] for fit in fits], click_error_px),
        fingertip_sigma_m=_fingertip_sigma_m(scored, pose, rms_px, click_error_px),
        view_turn_deg=view_turn_deg,
        view_distance_ratio=view_distance_ratio,
        held_out_px=held_out_px,
        held_out_frame=held_out_frame,
    )
    _LOG.info("wrist offset fit, %s hand: %d clicks, %.2f px RMS", side, result.n_clicks, result.rms_px)
    # The chosen answer reads like any other, so the log says that it was one of two.
    if result.ambiguous:
        _LOG.warning("wrist offset fit, %s hand: the clicks fit another orientation of the hand as well", side)
    # The RMS of a fit the bound stopped can look ordinary, so the log names what the number hides.
    if on_bound:
        _LOG.warning(
            "wrist offset fit, %s hand: stopped on the %.2f m translation bound", side, TRANSLATION_BOUND_M
        )
    return result


def offsets_record(
    offsets: Mapping[str, WristOffset],
    *,
    n_samples: int,
    now: datetime | None = None,
    install_rule: str | None = None,
    fits: Mapping[str, Mapping[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """The saved file's content for both hands' offsets, fitted on ``n_samples`` frames.

    ``now`` is the calibration time and defaults to the present; it is written with its offset from UTC.
    ``install_rule`` is the rule the caller holds an install to, in words, and ``fits`` what it held it
    against: per hand, the fit's figures, or None for a hand whose offset was not fitted this time. Both are
    stated under the file's ``provenance``, beside what made it; the keys readers of the offsets use are as
    they were. A wrist-offset fit has no grade, and the file says so with a null.
    """
    # A time without a zone is taken as local, so the stamp always says how far it is from UTC.
    moment = (datetime.now() if now is None else now).astimezone()
    record: dict[str, Any] = {
        "calibrated_at": moment.isoformat(timespec="seconds"),
        # The offsets are from the OpenXR controller pose, and are wrong for any other tracking of the wrist.
        POSE_SOURCE_KEY: OPENXR_POSES,
        "note": _NOTE,
        "n_samples": int(n_samples),
        "corr_left_deg": list(CORR_DEG),
        "corr_right_deg": list(CORR_DEG),
    }
    for side in SIDES:
        rotation, translation = export_offset(offsets[side])
        # The first two are this tool's own unknowns; readers use only the exported pair after them.
        record[side] = {
            "rot_about_origin_deg": list(offsets[side].rot_deg),
            "trans_offset_m": list(offsets[side].trans_m),
            f"hand_{side}_pico_rotation": rotation.tolist(),
            f"hand_{side}_pico_translation": translation.tolist(),
        }
    # A hand the caller names no fit for kept the offset it had: said as a null, never left out.
    evidence = None
    if fits is not None:
        evidence = {side: None if fits.get(side) is None else dict(fits[side]) for side in SIDES}
    provenance.stamp(
        record, tool=provenance.WRIST_OFFSET_FIT, grade=None, install_rule=install_rule, evidence=evidence
    )
    return record


def _numbers(entry: Mapping[str, Any], key: str, shape: tuple[int, ...], name: str) -> np.ndarray:
    """A finite array of the given shape from one hand's entry of the saved file."""
    # Text or ragged lists cannot become numbers at all, nor can a whole number too large for a float; the
    # operator is told which key, not shown a trace.
    try:
        values = np.asarray(entry.get(key), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise CalibrationFileError(f"{name}: {key} is not numeric") from None
    # A missing key arrives here as a lone NaN and fails on shape like any other wrong size.
    if values.shape != shape or not np.all(np.isfinite(values)):
        size = "x".join(str(n) for n in shape)
        raise CalibrationFileError(f"{name}: {key} must hold {size} finite numbers")
    return values


#: How far, in degrees, a file's stated correction may lie from ``CORR_DEG`` and be the same one: more than
#: rounding in a written file leaves, and far less than a fit could tell.
_SAME_CORRECTION_DEG = 0.01


class OtherCorrection(CalibrationFileError):
    """A wrist-offset file that states another correction between controller and wrist than ``CORR_DEG``.

    A sound file of another tool or version, unlike a damaged one: its offsets mean another wrist than this
    module would rebuild from them, so they are not read, and a caller can say that of the file.
    """


def _refuse_other_correction(record: Mapping[str, Any], key: str, name: str) -> None:
    """Refuse a saved file whose correction under ``key`` is stated and is not ``CORR_DEG``."""
    # A file from before the correction was written down, or from a tool that never wrote it, has the one
    # correction there has been.
    if key not in record:
        return
    stated = _numbers(record, key, (3,), name)
    # Compared as rotations: angles that differ can still be the same turn.
    if _rotation_apart_deg(euler_pose(*stated), _CORR) > _SAME_CORRECTION_DEG:
        raise OtherCorrection(
            f"{name}: {key} is {stated.tolist()}, and this software reads offsets made with {list(CORR_DEG)}"
        )


def offsets_from_record(record: Mapping[str, Any], name: str = WRIST_OFFSETS) -> dict[str, WristOffset]:
    """Both hands' offsets from a saved file's record; ``name`` is the file named in an error.

    They are read through the exported rotation and translation, which mean the same whatever produced the
    file; its ``rot_about_origin_deg`` and ``trans_offset_m`` depend on the base their producer started from.
    The exported pair is only half of the wrist: readers finish it with the file's ``corr_*_deg``. A file
    that states another correction than ``CORR_DEG`` therefore means another wrist than this module would
    rebuild from the same pair, and is refused; one that states none is read with ``CORR_DEG``.

    Only the record's shape is read here. Whether its numbers are for this project's controller pose is the
    record's ``pose_source`` stamp to say, and ``files.pose_source_problem`` reads it: a caller that builds
    on the offsets asks that first, since another tracking source's offsets have this very shape.
    """
    refuse_newer_layout(record, name)
    offsets = {}
    for side in SIDES:
        _refuse_other_correction(record, f"corr_{side}_deg", name)
        entry = record.get(side)
        # A file holding one hand, or something else under a hand's name, is not a calibration to start from.
        if not isinstance(entry, dict):
            raise CalibrationFileError(f"{name}: the {side} hand's entry is missing")
        rotation = _numbers(entry, f"hand_{side}_pico_rotation", (3, 3), name)
        translation = _numbers(entry, f"hand_{side}_pico_translation", (3,), name)
        # Anything else would be bent into the nearest rotation without a word: an offset nobody solved.
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
            raise CalibrationFileError(f"{name}: hand_{side}_pico_rotation is not a rotation matrix")
        offsets[side] = offset_from_export(rotation, translation)
    return offsets


def hands_with_offsets(record: Mapping[str, Any]) -> list[str]:
    """The hands a saved file's record holds an offset of this tool for, whether or not it can be read.

    The file is shared: another tool may keep its own keys in it, at the top level and inside a hand's entry.
    A hand with no entry, or whose entry holds neither of the exported keys, has no offset of this tool yet,
    so a record of the other tool alone names no hand here and is no damaged file. Something that is no
    object under a hand's name counts as that hand's: ``offsets_from_record`` is what refuses it.
    """
    held = []
    for side in SIDES:
        entry = record.get(side)
        exported = (f"hand_{side}_pico_rotation", f"hand_{side}_pico_translation")
        if side in record and (not isinstance(entry, dict) or any(key in entry for key in exported)):
            held.append(side)
    return held


def with_other_keys(record: Mapping[str, Any], installed: Mapping[str, Any]) -> dict[str, Any]:
    """``record``, as ``offsets_record`` made it, with every key of the ``installed`` file's record that it
    does not hold itself, at the top level and inside each hand's entry, each with the value it had.

    The file is shared with tools that keep other keys in it, and an install here must not drop them. A key
    this tool writes is this tool's: the record's value stands, whatever the installed file held under it.
    """
    merged = {**record, **{key: value for key, value in installed.items() if key not in record}}
    for side in SIDES:
        theirs = installed.get(side)
        if isinstance(theirs, dict):
            mine = record[side]
            merged[side] = {**mine, **{key: value for key, value in theirs.items() if key not in mine}}
    return merged
