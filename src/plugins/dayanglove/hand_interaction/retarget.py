# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retarget wrist-relative MANO/OpenPose joints to a configurable physical hand."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class HandTargets:
    """Radians, ordered thumb/index/middle/ring/little, proximal to distal."""

    flexion: np.ndarray
    spread: np.ndarray

    @classmethod
    def open(cls):
        return cls(np.zeros((5, 3)), np.zeros(5))


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-6:
        raise ValueError("Degenerate hand bone or palm basis")
    return vector / length


def _angle_delta(angle, reference):
    return (angle - reference + math.pi) % (2 * math.pi) - math.pi


class JointAngleRetargeter:
    """Remove wrist pose and hand size; preserve flexion and MCP spread.

    The physical proxy has hinge joints, so this intentionally retargets joint
    geometry rather than claiming to reproduce the full MANO skin deformation.
    """

    def __init__(
        self,
        max_flexion=1.65,
        max_spread=0.3,
        *,
        thumb_opposition=False,
        max_thumb_opposition=1.2,
        reference_joints=None,
    ):
        if not all(
            math.isfinite(x) and x > 0
            for x in (max_flexion, max_spread, max_thumb_opposition)
        ):
            raise ValueError("Joint limits must be finite and positive")
        self.max_flexion = max_flexion
        self.max_spread = max_spread
        self.thumb_opposition = thumb_opposition
        self.max_thumb_opposition = max_thumb_opposition
        self.reference, self._reference_thumb = (
            self._measure(reference_joints)
            if reference_joints is not None
            else (HandTargets.open(), None)
        )

    def retarget(self, joints21):
        measured, thumb = self._measure(joints21)
        flexion = measured.flexion - self.reference.flexion
        spread = measured.spread - self.reference.spread
        spread = (spread + math.pi / 2) % math.pi - math.pi / 2
        spread = np.clip(spread, -self.max_spread, self.max_spread)
        if self._reference_thumb is not None:
            flexion[0, 0], spread[0] = self._native_thumb_targets(thumb)
        elif self.thumb_opposition:
            spread[0] = np.clip(
                measured.spread[0] - self.reference.spread[0],
                0,
                self.max_thumb_opposition,
            )
        return HandTargets(np.clip(flexion, 0, self.max_flexion), spread)

    def _native_thumb_targets(self, thumb):
        # Scene axes are palm length, inward normal and width. The native CMC
        # rotates about +Y (abduction) inside a parent rotating about -X (opposition).
        ref_x, ref_y, ref_z = self._reference_thumb
        radius = math.hypot(ref_x, ref_z)
        x = float(np.clip(thumb[0], -radius, radius))
        z = math.copysign(math.sqrt(max(radius * radius - x * x, 0.0)), ref_z)
        measured_angle = math.atan2(thumb[1], thumb[2])
        rest_angle = math.atan2(ref_z, ref_x)
        best_error = math.inf
        for width in (z, -z):
            # Opposition leaves X unchanged. Either width sign can match X;
            # compare the directions attainable within the two joint limits.
            abduction = float(
                np.clip(
                    _angle_delta(rest_angle, math.atan2(width, x)), 0, self.max_flexion
                )
            )
            opposition = float(
                np.clip(
                    _angle_delta(measured_angle, math.atan2(ref_y, width)),
                    0,
                    self.max_thumb_opposition,
                )
            )
            ca, sa = math.cos(abduction), math.sin(abduction)
            co, so = math.cos(opposition), math.sin(opposition)
            rotated_width = ca * ref_z - sa * ref_x
            predicted = (
                ca * ref_x + sa * ref_z,
                co * ref_y + so * rotated_width,
                co * rotated_width - so * ref_y,
            )
            error = np.linalg.norm(thumb - predicted)
            if error < best_error - 1e-12:
                best_error, targets = error, (abduction, opposition)
        return targets

    def _measure(self, joints21):
        joints = np.asarray(joints21, dtype=float)
        if joints.shape != (21, 3) or not np.isfinite(joints).all():
            raise ValueError("Expected finite (21, 3) joints in metres")
        width = _unit(joints[5] - joints[17])
        longitudinal = _unit(joints[9] - joints[0])
        normal = _unit(np.cross(width, longitudinal))
        longitudinal = _unit(np.cross(normal, width))
        flexion, spread = np.zeros((5, 3)), np.zeros(5)
        for finger, start in enumerate((1, 5, 9, 13, 17)):
            points = np.vstack((joints[0], joints[start : start + 4]))
            bones = np.array([_unit(b) for b in np.diff(points, axis=0)])
            local_width = _unit(np.cross(normal, bones[0]))
            for segment in range(3):
                previous, current = bones[segment : segment + 2]
                # Remove spread before measuring flexion about the palm-width axis.
                a = previous - local_width * np.dot(previous, local_width)
                b = current - local_width * np.dot(current, local_width)
                if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-6:
                    raise ValueError("Degenerate projected finger bone")
                a, b = _unit(a), _unit(b)
                # Signed angles keep hyperextension from becoming an inward grasp.
                flexion[finger, segment] = -math.atan2(
                    float(np.dot(np.cross(a, b), local_width)),
                    float(np.clip(np.dot(a, b), -1, 1)),
                )
            projected_length = math.hypot(
                float(np.dot(bones[1], width)),
                float(np.dot(bones[1], longitudinal)),
            )
            # At a right-angle MCP bend, planar direction has no observable spread.
            # Use a deterministic neutral value instead of amplifying roundoff.
            if projected_length > 1e-6:
                spread[finger] = math.atan2(
                    float(np.dot(bones[1], width)),
                    float(np.dot(bones[1], longitudinal)),
                ) - math.atan2(
                    float(np.dot(bones[0], width)),
                    float(np.dot(bones[0], longitudinal)),
                )
        spread = (spread + math.pi / 2) % math.pi - math.pi / 2
        thumb = None
        if self.thumb_opposition:
            direction = _unit(joints[2] - joints[1])
            thumb = np.array(
                (
                    np.dot(direction, longitudinal),
                    np.dot(direction, normal),
                    np.dot(direction, width),
                )
            )
            spread[0] = math.atan2(thumb[1], thumb[2])
        return HandTargets(flexion, spread), thumb


class TargetFilter:
    """Time-based target filtering, independent of packet and render rates."""

    def __init__(self, time_constant=0.045):
        if not math.isfinite(time_constant) or time_constant <= 0:
            raise ValueError("time_constant must be finite and positive")
        self.time_constant = time_constant
        self.value = HandTargets.open()

    def advance(self, target, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        alpha = -math.expm1(-dt / self.time_constant)
        self.value = HandTargets(
            self.value.flexion + alpha * (target.flexion - self.value.flexion),
            self.value.spread + alpha * (target.spread - self.value.spread),
        )
        return self.value

    def reset(self):
        self.value = HandTargets.open()
