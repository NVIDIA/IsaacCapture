# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan smooth contact-preserving hand motion around an explicit object pivot."""

from dataclasses import dataclass
import math

import numpy as np

DEFAULT_ANGULAR_SPEED_RAD_S = math.radians(35)
DEFAULT_UPRIGHT_TOLERANCE_RAD = math.radians(0.1)


def _quaternion(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (4,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite wxyz quaternion")
    scale = float(np.max(np.abs(result)))
    if scale == 0:
        raise ValueError("Quaternion must have nonzero length")
    result = result / scale
    return result / np.linalg.norm(result)


def _position(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite xyz position")
    return result.copy()


def _multiply(left, right):
    return _quaternion(
        np.concatenate(
            (
                [left[0] * right[0] - np.dot(left[1:], right[1:])],
                left[0] * right[1:]
                + right[0] * left[1:]
                + np.cross(left[1:], right[1:]),
            )
        )
    )


def _rotate(quaternion, vector):
    cross = np.cross(quaternion[1:], vector)
    return vector + 2 * (quaternion[0] * cross + np.cross(quaternion[1:], cross))


@dataclass(frozen=True)
class UprightTarget:
    """Planned hand pose and ideal object orientation; completion is a plan state."""

    wrist_position_m: np.ndarray
    wrist_orientation_wxyz: np.ndarray
    progress: float
    complete: bool
    expected_bottle_orientation_wxyz: np.ndarray
    expected_bottle_position_m: np.ndarray


class ContactUprightMotion:
    """Rotate a contacted object upright by moving only the grasping hand.

    The planner emits hand targets; the caller owns contact validity and physics.
    An optional pivot, such as the bottle base, rotates the whole grasp rigidly.
    """

    def __init__(
        self,
        minimum_duration=1.5,
        max_angular_speed_rad_s=DEFAULT_ANGULAR_SPEED_RAD_S,
        upright_tolerance_rad=DEFAULT_UPRIGHT_TOLERANCE_RAD,
    ):
        if not all(
            math.isfinite(value) and value > 0
            for value in (
                minimum_duration,
                max_angular_speed_rad_s,
                upright_tolerance_rad,
            )
        ):
            raise ValueError(
                "Motion duration, angular speed and tolerance must be finite and positive"
            )
        if upright_tolerance_rad >= math.pi:
            raise ValueError("Upright tolerance must be smaller than pi radians")
        self.minimum_duration = float(minimum_duration)
        self.max_angular_speed_rad_s = float(max_angular_speed_rad_s)
        self.upright_tolerance_rad = float(upright_tolerance_rad)
        self.status = "idle"
        self.reason = ""
        self._clear()

    def _clear(self):
        self._active = False
        self._hand_position = None
        self._hand_orientation = None
        self._bottle_position = None
        self._bottle_orientation = None
        self._pivot = None
        self._axis = None
        self.correction_angle_rad = 0.0
        self.duration_s = 0.0
        self.elapsed_s = 0.0

    @property
    def active(self):
        return self._active

    def start(
        self,
        hand_position_m,
        hand_orientation_wxyz,
        bottle_position_m,
        bottle_orientation_wxyz,
        contact=True,
        pivot_m=None,
    ):
        if self.active:
            self.reason = "An upright motion is already active"
            return False
        self._clear()
        if not isinstance(contact, (bool, np.bool_)):
            self.status, self.reason = "invalid_input", "Contact must be a boolean"
            return False
        if not contact:
            self.status, self.reason = (
                "no_contact",
                "Fresh physical bottle contact is required",
            )
            return False
        try:
            hand_position = _position(hand_position_m)
            hand_orientation = _quaternion(hand_orientation_wxyz)
            bottle_position = _position(bottle_position_m)
            bottle_orientation = _quaternion(bottle_orientation_wxyz)
            pivot = bottle_position.copy() if pivot_m is None else _position(pivot_m)
        except (TypeError, ValueError, OverflowError) as exc:
            self.status, self.reason = "invalid_input", str(exc)
            return False
        up = _rotate(bottle_orientation, np.array((0.0, 0.0, 1.0)))
        up /= np.linalg.norm(up)
        cross = np.cross(up, (0.0, 0.0, 1.0))
        sine = float(np.linalg.norm(cross))
        cosine = float(np.clip(up[2], -1.0, 1.0))
        angle = math.atan2(sine, cosine)
        if angle <= self.upright_tolerance_rad:
            self.status, self.reason = (
                "already_upright",
                "The bottle axis is already upright",
            )
            return False
        if sine > 1e-10:
            axis = cross / sine
        else:
            # An upside-down bottle has no unique shortest axis; choose world X.
            axis = np.array((1.0, 0.0, 0.0))
            axis -= up * np.dot(axis, up)
            axis /= np.linalg.norm(axis)
        self._hand_position, self._hand_orientation = hand_position, hand_orientation
        self._bottle_position, self._bottle_orientation = (
            bottle_position,
            bottle_orientation,
        )
        self._pivot = pivot
        self._axis = axis
        self.correction_angle_rad = angle
        # The quintic ease derivative peaks at 1.875 at normalized time 0.5.
        self.duration_s = max(
            self.minimum_duration, 1.875 * angle / self.max_angular_speed_rad_s
        )
        self._active = True
        self.status, self.reason = "rotating", ""
        return True

    def advance(self, dt):
        """Return a new target; return None before start or after cancellation."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if self._hand_position is None:
            return None
        self.elapsed_s = min(self.duration_s, self.elapsed_s + dt)
        progress = self.elapsed_s / self.duration_s
        eased = progress**3 * (10 + progress * (-15 + 6 * progress))
        half_angle = 0.5 * self.correction_angle_rad * eased
        correction = np.concatenate(
            ([math.cos(half_angle)], self._axis * math.sin(half_angle))
        )
        complete = self.elapsed_s >= self.duration_s
        if complete:
            self._active = False
            self.status = "complete"
        return UprightTarget(
            self._pivot + _rotate(correction, self._hand_position - self._pivot),
            _multiply(correction, self._hand_orientation),
            progress,
            complete,
            _multiply(correction, self._bottle_orientation),
            self._pivot + _rotate(correction, self._bottle_position - self._pivot),
        )

    def cancel(self):
        self._clear()
        self.status, self.reason = "cancelled", ""
