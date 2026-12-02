# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A synthetic take for the wrist-offset tests: a head camera, two gloved hands moving in its view, and
controllers placed where a known offset says they must be. Tracking is produced in OpenXR axes, as recorded.

The head camera comes with either lens model: the hands are placed in the camera's frame, so the same take
serves both, and only where its points land in the picture differs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from egocap.calibration.files import FISHEYE, Intrinsics
from egocap.calibration.frames import R_OPENXR_FROM_FLU, euler_pose, homogeneous, invert_pose
from egocap.calibration.hand_view import build_samples
from egocap.calibration.wrist_offset import (
    FINGER_SLOTS,
    SIDES,
    TIP_SLOTS,
    HandSample,
    WristOffset,
    joints_px,
    wrist_in_controller,
)

FRAME_WH = (1280, 800)
INTRINSICS = Intrinsics(
    K=np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 400.0], [0.0, 0.0, 1.0]]),
    dist=np.array([-0.05, 0.01, 0.0, 0.0, 0.0]),
    image_size_wh=FRAME_WH,
    record={},
)
#: A fisheye head camera for the same picture: about 130 degrees across and 80 down.
FISHEYE_INTRINSICS = Intrinsics(
    K=np.array([[560.0, 0.0, 648.0], [0.0, 558.0, 394.0], [0.0, 0.0, 1.0]]),
    dist=np.array([-0.03, 0.004, -0.001, 0.0002]),
    image_size_wh=FRAME_WH,
    record={},
    model=FISHEYE,
)
# A camera's optical axes (X right, Y down, Z forward) written in forward-left-up axes, then pitched down
# toward where hands are held.
_OPTICAL_IN_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_HEADSET_CAMERA = euler_pose(0.0, 35.0, 0.0) @ homogeneous(_OPTICAL_IN_FLU, [0.0, 0.0, 0.0])
T_HEADSET_CAMERA[:3, 3] = [0.07, 0.0, -0.03]

TRUTH = {
    "left": WristOffset(rot_deg=(25.0, -40.0, 100.0), trans_m=(0.02, -0.03, 0.08)),
    "right": WristOffset(rot_deg=(-150.0, 20.0, -70.0), trans_m=(-0.01, 0.04, 0.06)),
}

# In the wrist frame X points to the thumb side and Z back along the forearm; Y leaves the back of a left
# hand and the palm of a right one. These hold each hand palm down with its fingers pointing away from the
# camera, in the camera's optical axes.
_PALM_DOWN_IN_CAMERA = {"left": np.diag([1.0, -1.0, -1.0]), "right": np.diag([-1.0, 1.0, -1.0])}

# Each finger in the recorded skeleton's axes (+Z toward the fingers, +X out of the palm), for a right hand:
# where it leaves the palm (y, z), how far it splays toward +Y in degrees, and its bone lengths in meters.
_FINGER_SHAPES = {
    "thumb": ((0.030, 0.020), 50.0, (0.040, 0.030, 0.025)),
    "index": ((0.025, 0.030), 10.0, (0.060, 0.040, 0.025, 0.020)),
    "middle": ((0.005, 0.030), 0.0, (0.065, 0.045, 0.028, 0.020)),
    "ring": ((-0.012, 0.030), -8.0, (0.060, 0.040, 0.026, 0.020)),
    "little": ((-0.028, 0.028), -18.0, (0.055, 0.032, 0.020, 0.018)),
}


def flu_to_openxr(pose: np.ndarray) -> np.ndarray:
    """A pose in forward-left-up world axes as the recorder would have stored it."""
    return homogeneous(R_OPENXR_FROM_FLU @ pose[:3, :3] @ R_OPENXR_FROM_FLU.T, R_OPENXR_FROM_FLU @ pose[:3, 3])


def splayed_hand(side: str, curl_deg: float = 10.0) -> np.ndarray:
    """A (25, 4, 4) open hand in the recorded skeleton's axes, each bone bent ``curl_deg`` toward the palm."""
    # The thumb is on the +Y side of a right hand and the -Y side of a left one.
    mirror = 1.0 if side == "right" else -1.0
    joints = np.tile(np.eye(4), (25, 1, 1))
    for finger, ((y, z), splay_deg, lengths) in _FINGER_SHAPES.items():
        point = np.array([0.0, mirror * y, z])
        along = np.array([0.0, mirror * np.sin(np.radians(splay_deg)), np.cos(np.radians(splay_deg))])
        slots = FINGER_SLOTS[finger]
        joints[slots[0], :3, 3] = point
        for bone, (slot, length) in enumerate(zip(slots[1:], lengths), start=1):
            bend = np.radians(bone * curl_deg)
            point = point + length * (np.cos(bend) * along + np.sin(bend) * np.array([1.0, 0.0, 0.0]))
            joints[slot, :3, 3] = point
    return joints


@dataclass
class Take:
    """Per-frame tracking of a synthetic take, in OpenXR axes, ready for ``build_samples``."""

    frame_valid: np.ndarray
    head: np.ndarray
    controllers: dict[str, np.ndarray]
    hands: dict[str, np.ndarray]
    hands_valid: dict[str, np.ndarray]

    def over(self, seconds: float) -> np.ndarray:
        """The take's frame times when it lasted ``seconds``, its frames evenly spaced."""
        return np.linspace(0.0, seconds, len(self.frame_valid))

    def samples(self, intrinsics=INTRINSICS, **options):
        return build_samples(
            self.frame_valid,
            self.head,
            self.controllers,
            self.hands,
            self.hands_valid,
            intrinsics,
            T_HEADSET_CAMERA,
            FRAME_WH,
            **options,
        )


def make_take(n_frames: int = 60, truth: dict[str, WristOffset] = TRUTH) -> Take:
    """A take whose controllers sit exactly where ``truth`` puts them relative to each moving wrist."""
    head, controllers, hands = [], {side: [] for side in SIDES}, {side: [] for side in SIDES}
    for t in np.linspace(0.0, 1.0, n_frames):
        swing = 2.0 * np.pi * t
        head_flu = euler_pose(0.0, 8.0 * np.sin(swing), 15.0 * np.cos(swing))
        head_flu[:3, 3] = [0.05 * np.sin(swing), 0.03 * t, 1.6]
        head.append(flu_to_openxr(head_flu))
        for side, lateral in (("left", -0.13), ("right", 0.13)):
            # Each hand wanders and turns in front of the camera so the frames show different poses.
            phase = swing if side == "left" else 1.7 * swing + 1.0
            in_camera = homogeneous(_PALM_DOWN_IN_CAMERA[side], np.zeros(3)) @ euler_pose(
                35.0 * np.sin(phase), 30.0 * np.cos(1.3 * phase), 40.0 * np.sin(0.7 * phase + 0.5)
            )
            in_camera[:3, 3] = [
                lateral + 0.05 * np.sin(phase),
                0.04 * np.cos(1.3 * phase),
                0.42 + 0.08 * np.sin(0.7 * phase),
            ]
            wrist = head_flu @ T_HEADSET_CAMERA @ in_camera
            controllers[side].append(flu_to_openxr(wrist @ invert_pose(wrist_in_controller(truth[side]))))
            hands[side].append(splayed_hand(side, curl_deg=10.0 + 8.0 * np.sin(phase)))
    return Take(
        frame_valid=np.ones(n_frames, dtype=bool),
        head=np.array(head),
        controllers={side: np.array(poses) for side, poses in controllers.items()},
        hands={side: np.array(poses) for side, poses in hands.items()},
        hands_valid={side: np.ones(n_frames, dtype=bool) for side in SIDES},
    )


# How a wearer holds a left hand in front of the head camera, pose by pose: where the wrist is from the head
# (forward, left, up, in meters), which way the fingers point and which way the thumb side faces, in
# forward-left-up axes. The right hand mirrors each across the body. The hands hang from elbows below the
# head, as arms do: ``make_take`` places its hands in the camera's frame instead, where no arm could hold them.
WORN_POSES = (
    # On a table, palm down: the thumb toward the body's middle.
    ((0.35, 0.15, -0.45), (1.0, 0.0, -0.1), (0.0, -1.0, 0.0)),
    # Raised, fingers up, the back of the hand toward the face.
    ((0.35, 0.12, -0.20), (0.5, 0.0, 0.85), (0.0, -1.0, 0.0)),
    # Palms facing each other, thumbs up.
    ((0.40, 0.14, -0.35), (1.0, 0.0, 0.2), (0.0, 0.0, 1.0)),
    # Raised with the palm toward the face: the thumb outward.
    ((0.30, 0.12, -0.25), (0.6, 0.0, 0.8), (0.0, 1.0, 0.2)),
    # Reaching forward and down.
    ((0.50, 0.18, -0.50), (1.0, 0.1, -0.3), (0.0, -1.0, 0.3)),
)


def _wrist_rotation(fingers, thumb) -> np.ndarray:
    """The wrist frame whose fingers point one way and whose thumb side faces another: X to the thumb side,
    Z back along the forearm."""
    back = -np.asarray(fingers, dtype=np.float64) / np.linalg.norm(fingers)
    across = np.asarray(thumb, dtype=np.float64)
    across = across - (across @ back) * back
    across /= np.linalg.norm(across)
    return np.column_stack([across, np.cross(back, across), back])


def worn_take(
    truth: dict[str, WristOffset] = TRUTH, n_frames: int = 60, poses=WORN_POSES, wander_deg: float = 12.0
) -> Take:
    """A take of a wearer's hands held as ``poses`` say, a stretch of frames each, with the wrists wandering
    a few centimeters and ``wander_deg`` about each pose; the controllers sit where ``truth`` puts them."""
    rng = np.random.default_rng(0)
    head, controllers, hands = [], {side: [] for side in SIDES}, {side: [] for side in SIDES}
    for frame in range(n_frames):
        head_flu = euler_pose(0.0, 0.0, 10.0 * np.sin(frame / 7.0))
        head_flu[:3, 3] = [0.02 * np.sin(frame / 5.0), 0.0, 1.6]
        head.append(flu_to_openxr(head_flu))
        position, fingers, thumb = poses[(frame * len(poses)) // n_frames]
        for side, mirror in (("left", 1.0), ("right", -1.0)):
            across_body = np.array([1.0, mirror, 1.0])
            rotation = _wrist_rotation(across_body * fingers, across_body * thumb)
            rotation = rotation @ euler_pose(*rng.normal(0.0, wander_deg, 3))[:3, :3]
            wrist = head_flu @ homogeneous(rotation, across_body * position + rng.normal(0.0, 0.03, 3))
            controllers[side].append(flu_to_openxr(wrist @ invert_pose(wrist_in_controller(truth[side]))))
            hands[side].append(splayed_hand(side, curl_deg=10.0 + 8.0 * np.sin(frame)))
    return Take(
        frame_valid=np.ones(n_frames, dtype=bool),
        head=np.array(head),
        controllers={side: np.array(poses) for side, poses in controllers.items()},
        hands={side: np.array(poses) for side, poses in hands.items()},
        hands_valid={side: np.ones(n_frames, dtype=bool) for side in SIDES},
    )


def true_clicks(samples, offsets: dict[str, WristOffset] = TRUTH, noise_px: float = 0.0, seed: int = 0):
    """A click on every fingertip that the offsets put inside the image, optionally a little off."""
    rng = np.random.default_rng(seed)
    clicks = []
    for index, sample in enumerate(samples):
        for side in SIDES:
            tips = joints_px(sample, side, offsets[side])[list(TIP_SLOTS)]
            for finger, (u, v) in enumerate(tips):
                if 0 <= u < FRAME_WH[0] and 0 <= v < FRAME_WH[1]:
                    du, dv = rng.normal(0.0, noise_px, 2) if noise_px else (0.0, 0.0)
                    clicks.append((index, side, finger, float(u + du), float(v + dv)))
    return clicks


def rotation_apart_deg(first: WristOffset, second: WristOffset) -> float:
    """The angle between the wrist frames two offsets give, whatever Euler angles describe them."""
    turn = wrist_in_controller(first)[:3, :3].T @ wrist_in_controller(second)[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0))))


def translation_apart_m(first: WristOffset, second: WristOffset) -> float:
    """The distance between the wrist origins two offsets give."""
    return float(np.linalg.norm(np.subtract(first.trans_m, second.trans_m)))


def placed_sample(points: dict[str, tuple[float, float, float]], intrinsics: Intrinsics = INTRINSICS, valid=None):
    """A sample whose camera sits at the world origin, with each controller at a point in its optical frame."""
    return HandSample(
        frame_index=0,
        intrinsics=intrinsics,
        T_camera_world=np.eye(4),
        controller_world={side: homogeneous(np.eye(3), points[side]) for side in SIDES},
        hand_local={side: splayed_hand(side) for side in SIDES},
        hand_valid=valid or {side: True for side in SIDES},
    )


def placed_controller(point: tuple[float, float, float]) -> np.ndarray:
    """A controller pose, as recorded, at a point in the optical frame of a camera on an unmoved headset."""
    return flu_to_openxr(T_HEADSET_CAMERA @ homogeneous(np.eye(3), point))


def placed_take(left: list[tuple[float, float, float]], right: list[tuple[float, float, float]]) -> Take:
    """A take on an unmoved headset whose controllers sit at the given optical-frame points, frame by frame."""
    return Take(
        frame_valid=np.ones(len(left), dtype=bool),
        head=np.tile(np.eye(4), (len(left), 1, 1)),
        controllers={
            "left": np.array([placed_controller(point) for point in left]),
            "right": np.array([placed_controller(point) for point in right]),
        },
        hands={side: np.tile(splayed_hand(side), (len(left), 1, 1, 1)) for side in SIDES},
        hands_valid={side: np.ones(len(left), dtype=bool) for side in SIDES},
    )
