# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What an operator sees while calibrating the wrist offset: the frames of a take chosen for clicking, the
overlay a browser draws over each, and the live guide for recording a take worth choosing frames from.

Tracking arrives here in OpenXR axes as recorded and leaves in forward-left-up world axes (see ``frames``).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from egocap.calibration.camera_model import in_picture, project, project_world, resampled_K
from egocap.calibration.files import Intrinsics
from egocap.calibration.frames import invert_pose, openxr_poses_to_flu
from egocap.calibration.wrist_offset import (
    JOINT_COUNT,
    SIDES,
    TIP_SLOTS,
    HandSample,
    WristOffset,
    fingers_run_outward,
    joints_px,
    wrist_in_controller,
)

_LOG = logging.getLogger("isaaccapture.egocap.hand_view")

_AXIS_NAMES = ("origin", "x", "y", "z")
#: How much of each end of a take is not sampled, in seconds. An operator starts a take and then raises the
#: hands into view, and lowers one to stop it: the frames there show hands that are not posed yet or no longer.
EDGE_MARGIN_S = 3.0
#: The most of a take's length either end's margin takes, so a take of a few seconds keeps its middle.
EDGE_MARGIN_SHARE = 0.15
#: A hand whose fingers run outward from the wrist in fewer than this share of its frames is taken for one
#: whose joints arrive in another order. One frame says nothing, since a curled finger breaks the order in a
#: sound skeleton; a wrong order breaks it in every frame.
_OUTWARD_SHARE = 0.5
#: What the operator is told of such a hand before any fingertip is clicked on it.
JOINT_ORDER_PROBLEM = (
    "The {side} glove's skeleton is not in the expected joint order: in most frames its fingers' joints do not "
    "lie successively further from the wrist. Do not click on it: offsets fitted to this skeleton would be wrong."
)


class HandViewError(ValueError):
    """A take or a picture the wrist-offset tool cannot work from; the message is written for the operator."""


def scale_K(K: np.ndarray, from_wh: tuple[int, int], to_wh: tuple[int, int]) -> np.ndarray:
    """A camera matrix solved at one image size, for the same picture delivered at another scale, by the
    package's one rule for a resampled picture (``camera_model.resampled_K``).

    Raises ``HandViewError`` for a size of any other shape: that is a crop or a stretch of the calibrated
    picture, which no scaling of the matrix describes.
    """
    (from_w, from_h), (to_w, to_h) = from_wh, to_wh
    # A resize keeps the picture's shape to within the pixel it rounds away, at whichever size is coarser.
    if abs(to_w * from_h - to_h * from_w) > max(from_w, from_h, to_w, to_h):
        raise HandViewError(
            f"The head camera's installed intrinsics are for a {from_w}x{from_h} image but its picture is "
            f"{to_w}x{to_h}, which is not that image at another scale. Calibrate the headset again at this size."
        )
    return resampled_K(K, to_w / from_w, to_h / from_h)


def _camera_at(intrinsics: Intrinsics, frame_size_wh: tuple[int, int]) -> Intrinsics:
    """A calibrated camera as it delivers pictures of another size: the same picture at another scale.

    Only the matrix changes. Under either lens model the distortion coefficients act on the direction a
    pixel looks along, not on pixels, so they are the same at every scale. Raises ``HandViewError`` as
    ``scale_K`` does.
    """
    size = (int(frame_size_wh[0]), int(frame_size_wh[1]))
    return dataclasses.replace(
        intrinsics, K=scale_K(intrinsics.K, intrinsics.image_size_wh, size), image_size_wh=size
    )


def _world_camera(head_openxr: np.ndarray, T_headset_camera: np.ndarray) -> np.ndarray:
    """The head camera's pose in the forward-left-up world, for head poses recorded in OpenXR axes."""
    return openxr_poses_to_flu(head_openxr) @ T_headset_camera


def _points(pixels: np.ndarray) -> list[list[float] | None]:
    """Pixels as JSON values: ``[u, v]``, or ``None`` where a point has no finite pixel."""
    return [[float(u), float(v)] if np.isfinite(u) and np.isfinite(v) else None for u, v in pixels]


def _away_from_the_ends(frame_times: np.ndarray, edge_margin_s: float) -> np.ndarray:
    """Which frames of a take lie further from its first and its last frame than the margin its ends are
    given: ``edge_margin_s``, and at most ``EDGE_MARGIN_SHARE`` of the take's length."""
    times = np.asarray(frame_times, dtype=np.float64)
    known = np.isfinite(times)
    # A take with no frame time to go by has no ends to keep away from, and no frame to choose either.
    if not known.any():
        return known
    first, last = times[known].min(), times[known].max()
    margin = min(edge_margin_s, EDGE_MARGIN_SHARE * (last - first))
    # A time that is not a number compares false, so its frame is left out with the ends.
    with np.errstate(invalid="ignore"):
        return (times - first >= margin) & (last - times >= margin)


def build_samples(
    frame_valid: np.ndarray,
    head_world: np.ndarray,
    controllers_world: Mapping[str, np.ndarray],
    hands_local: Mapping[str, np.ndarray],
    hands_valid: Mapping[str, np.ndarray],
    intrinsics: Intrinsics,
    T_headset_camera: np.ndarray,
    frame_size_wh: tuple[int, int],
    *,
    n_samples: int = 40,
    margin_px: float = 200.0,
    start_offsets: Mapping[str, WristOffset] | None = None,
    frame_times: np.ndarray | None = None,
    edge_margin_s: float = EDGE_MARGIN_S,
) -> list[HandSample]:
    """Choose the frames of a take to click fingertips in.

    The rule, in order:

    - only frames the tracking covers (``frame_valid``: the headset and both controllers);
    - not the ends of the take: with ``frame_times``, the frames' times in seconds, a frame nearer the
      take's first or last frame than ``edge_margin_s`` is left out, the margin being at most
      ``EDGE_MARGIN_SHARE`` of the take's length;
    - a hand shows in a frame when its glove delivered a pose there and its wrist, under the start offsets,
      projects within ``margin_px`` of the picture;
    - the frames that show both hands are spread evenly over; when they are too few to fit from, the frames
      that show either hand are, and a hand whose glove gave no pose in a chosen frame is marked invalid
      there, which keeps it from being drawn or fitted in that frame.

    The arrays hold the take's tracking at each head-camera frame's time, in OpenXR axes as recorded: head
    and controller poses (N, 4, 4), skeletons (N, 25, 4, 4) and per-hand validity (N,), keyed by hand.
    ``frame_size_wh`` is the video's size, which the intrinsics are scaled to. Raises ``HandViewError``
    when too few frames show a hand, or when the video is not the calibrated picture at another scale.
    """
    offsets = {side: WristOffset() for side in SIDES} if start_offsets is None else start_offsets
    # Refused here, before any frame is chosen, when the video is another shape than the calibrated picture.
    camera = _camera_at(intrinsics, frame_size_wh)
    usable = np.asarray(frame_valid, dtype=bool)
    # The first and last seconds show the operator starting and stopping the take, not posed hands.
    if frame_times is not None:
        usable = usable & _away_from_the_ends(frame_times, edge_margin_s)
    # A frame the tracking does not cover holds placeholder poses, so those are dropped before any math.
    frames = np.flatnonzero(usable)
    world_camera = _world_camera(np.asarray(head_world)[frames], T_headset_camera)
    controllers = {side: openxr_poses_to_flu(np.asarray(controllers_world[side])[frames]) for side in SIDES}

    # There is something to click only where a glove gave a pose and its wrist is near the image. The margin
    # allows for the start offset being wrong: the hand can be in view while its assumed wrist is not.
    shows = {}
    for side in SIDES:
        wrist = (controllers[side] @ wrist_in_controller(offsets[side]))[:, :3, 3]
        in_camera = np.einsum("nji,nj->ni", world_camera[:, :3, :3], wrist - world_camera[:, :3, 3])
        near_image = in_picture(project(in_camera, camera), frame_size_wh, margin_px)
        shows[side] = near_image & np.asarray(hands_valid[side], dtype=bool)[frames]
    shows_both, shows_either = np.logical_and(*shows.values()), np.logical_or(*shows.values())
    needed = max(3, n_samples // 2)
    # A frame with one hand in it is half a frame's labelling, so those are fallen back on, not mixed in.
    both_suffice = int(shows_both.sum()) >= needed
    rows = np.flatnonzero(shows_both if both_suffice else shows_either)
    _LOG.info(
        "wrist offset sampling: of %d frames away from the take's ends, %d show both gloved hands and %d "
        "either; choosing among those that show %s",
        len(frames),
        int(shows_both.sum()),
        int(shows_either.sum()),
        "both" if both_suffice else "either",
    )
    # A handful of frames cannot show the hands in enough different poses to fit from.
    if len(rows) < needed:
        raise HandViewError(
            f"Only {len(rows)} head-camera frames show a gloved hand and the fit needs at least {needed}. "
            "Record a take with both hands held where the head camera can see them."
        )

    # Frames are evenly spaced in time, so evenly spaced picks are evenly spread in time.
    spread = np.linspace(0, len(rows) - 1, min(n_samples, len(rows)))
    samples = []
    for row in rows[np.unique(np.round(spread).astype(int))]:
        frame = int(frames[row])
        samples.append(
            HandSample(
                frame_index=frame,
                intrinsics=camera,
                T_camera_world=invert_pose(world_camera[row]),
                controller_world={side: controllers[side][row] for side in SIDES},
                hand_local={side: np.asarray(hands_local[side][frame], dtype=np.float64) for side in SIDES},
                hand_valid={side: bool(hands_valid[side][frame]) for side in SIDES},
            )
        )
    return samples


def joint_order_problems(samples: Sequence[HandSample]) -> dict[str, str]:
    """For each hand whose recorded skeleton does not run as a hand does, the sentence that says so, by hand;
    empty when both do.

    The fingertip a click belongs to is found by its slot in the skeleton. Gloves whose software delivers the
    joints in another order put fingertips in other slots, and no fit brings the error down.
    """
    problems = {}
    for side in SIDES:
        # A frame without a glove pose holds a placeholder, and one with a joint missing cannot be judged.
        seen = (fingers_run_outward(sample.hand_local[side]) for sample in samples if sample.hand_valid[side])
        judged = [outward for outward in seen if outward is not None]
        if judged and sum(judged) < _OUTWARD_SHARE * len(judged):
            _LOG.warning("the %s glove's fingers run outward in %d of %d frames", side, sum(judged), len(judged))
            problems[side] = JOINT_ORDER_PROBLEM.format(side=side)
    return problems


def _axes_px(sample: HandSample, T_world_frame: np.ndarray, length_m: float) -> dict[str, list[float] | None]:
    """Pixels of a frame's origin and of the ends of its three axes drawn ``length_m`` long."""
    origin = T_world_frame[:3, 3]
    points = np.vstack([origin, origin + length_m * T_world_frame[:3, :3].T])
    pixels = project_world(points, sample.T_camera_world, sample.intrinsics)
    return dict(zip(_AXIS_NAMES, _points(pixels)))


def overlay(
    sample: HandSample, offsets: Mapping[str, WristOffset], *, axis_length_m: float = 0.08
) -> dict[str, Any]:
    """What a browser draws over a sampled frame under the given offsets, per hand, as JSON values.

    Each hand has ``valid``, ``joints_px`` (a pixel per skeleton slot), ``tips_px`` (the fingertips in the
    order of ``FINGERS``), ``wrist_axes_px`` (the calibrated wrist frame) and ``controller_axes_px`` (the
    raw controller frame, drawn at half the length). A point with no pixel is ``None``.
    """
    drawn = {}
    for side in SIDES:
        valid = bool(sample.hand_valid[side])
        # Without a glove pose the stored skeleton is a placeholder, and drawing it would invite a click.
        joints = _points(joints_px(sample, side, offsets[side])) if valid else [None] * JOINT_COUNT
        controller = sample.controller_world[side]
        drawn[side] = {
            "valid": valid,
            "joints_px": joints,
            "tips_px": [joints[slot] for slot in TIP_SLOTS],
            "wrist_axes_px": _axes_px(sample, controller @ wrist_in_controller(offsets[side]), axis_length_m),
            "controller_axes_px": _axes_px(sample, controller, axis_length_m / 2.0),
        }
    return drawn


class HandViewGuide:
    """Tells an operator recording a take for the wrist-offset fit whether the head camera is seeing the hands.

    A hand is counted when its controller is tracked, its glove is delivering joints and the controller
    projects inside the image, at most once every ``min_gap_s``. The take is ready once each hand has been
    counted ``needed`` times: counts that far apart are different moments of a moving hand, so the frames
    later chosen from the take show distinct poses and not one pose many times over. One guide covers one
    recording, and it is not safe to call from more than one thread.
    """

    HEADSET_HINT = "The headset is not being tracked. Put it on and keep it awake."
    CONTROLLER_HINT = "The {side} controller is not being tracked."
    GLOVE_HINT = "The {side} glove is not sending finger joints. Put both gloves on and check their connection."
    VIEW_HINT = "Hold both hands where the head camera can see them."
    MOVE_HINT = "Keep both hands in view and move them through different poses and distances."
    DONE_HINT = "Enough has been collected. You can stop the recording."

    def __init__(
        self,
        intrinsics: Intrinsics,
        T_headset_camera: np.ndarray,
        frame_size_wh: tuple[int, int],
        *,
        min_gap_s: float = 0.5,
        needed: int = 40,
    ) -> None:
        """Guide for a head camera delivering ``frame_size_wh`` images, with its installed calibration.

        Raises ``HandViewError`` when those images are not the calibrated picture at another scale.
        """
        # The live image can be the calibrated picture at another scale, and nothing else: a guide drawn
        # through a stretched camera would count hands where they are not.
        self._camera = _camera_at(intrinsics, frame_size_wh)
        self._T_headset_camera = np.asarray(T_headset_camera, dtype=np.float64)
        self._frame_size_wh = frame_size_wh
        self._min_gap_s = min_gap_s
        self._needed = needed
        self._counts = {side: 0 for side in SIDES}
        self._counted_at: dict[str, float | None] = {side: None for side in SIDES}

    def _observe_hand(
        self,
        side: str,
        T_camera_world: np.ndarray | None,
        controller: np.ndarray | None,
        glove_present: bool,
        now_seconds: float,
    ) -> dict[str, Any]:
        """One hand's state for this observation, counting it when it is in view and due."""
        pixel, in_view = None, False
        # Seeing the controller takes both ends of the projection: the camera's pose and the controller's.
        if T_camera_world is not None and controller is not None:
            origin = openxr_poses_to_flu(controller)[:3, 3]
            projected = project_world(origin, T_camera_world, self._camera)
            pixel, in_view = _points(projected)[0], bool(in_picture(projected, self._frame_size_wh)[0])
        counted_at = self._counted_at[side]
        # Counting no more often than the gap is what makes the count mean time spent in view.
        due = counted_at is None or now_seconds - counted_at >= self._min_gap_s
        if in_view and glove_present and due:
            self._counts[side] += 1
            self._counted_at[side] = now_seconds
        return {
            "controller_tracked": controller is not None,
            "glove_present": glove_present,
            "in_view": in_view,
            "pixel": pixel,
            "observations": self._counts[side],
        }

    def observe(
        self,
        head_pose: np.ndarray | None,
        controllers: Mapping[str, np.ndarray | None],
        hands_present: Mapping[str, bool],
        now_seconds: float,
    ) -> dict[str, Any]:
        """Take in the latest tracking and report, as JSON values, what the operator should know.

        Poses are 4x4 in OpenXR axes, or ``None`` when not received; ``hands_present`` says whether each
        glove is delivering joints, and ``now_seconds`` is a monotonic clock. The report holds
        ``head_tracked``, per-hand state under ``hands`` (``controller_tracked``, ``glove_present``,
        ``in_view``, the controller's ``pixel`` and its running ``observations``), ``needed``, ``ready``
        and ``hints``, most pressing first.
        """
        head_tracked = head_pose is not None
        # Without the head there is no camera pose, and so no telling where a controller appears.
        T_camera_world = invert_pose(_world_camera(head_pose, self._T_headset_camera)) if head_tracked else None
        hands = {
            side: self._observe_hand(
                side, T_camera_world, controllers[side], bool(hands_present[side]), now_seconds
            )
            for side in SIDES
        }
        ready = all(self._counts[side] >= self._needed for side in SIDES)

        # Hints run from what must be fixed first to what merely helps.
        hints = []
        if not head_tracked:
            hints.append(self.HEADSET_HINT)
        hints += [
            self.CONTROLLER_HINT.format(side=side) for side in SIDES if not hands[side]["controller_tracked"]
        ]
        hints += [self.GLOVE_HINT.format(side=side) for side in SIDES if not hands[side]["glove_present"]]
        # Whether a hand is in view is only known while the headset and both controllers are tracked.
        tracked = head_tracked and all(hands[side]["controller_tracked"] for side in SIDES)
        if tracked and not all(hands[side]["in_view"] for side in SIDES):
            hints.append(self.VIEW_HINT)
        # Being done is worth saying whatever else is wrong; before that, the hint to keep moving is for
        # when nothing is.
        if ready:
            hints.append(self.DONE_HINT)
        elif not hints:
            hints.append(self.MOVE_HINT)
        return {
            "head_tracked": head_tracked,
            "hands": hands,
            "needed": self._needed,
            "ready": ready,
            "hints": hints,
        }
