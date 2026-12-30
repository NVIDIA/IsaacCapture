# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gripper target: one pose and one opening, driven by one input at a time.

An absolute input gives a pose to follow, an incremental input gives a rate to
integrate. Switching input never moves the target. Everything is in one frame,
the caller's; no session, no renderer.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Box:
    """An axis-aligned box: where an incremental input may take the target."""

    low: np.ndarray  # (3,)
    high: np.ndarray  # (3,)

    def __post_init__(self) -> None:
        for name in ("low", "high"):
            object.__setattr__(
                self, name, np.asarray(getattr(self, name), dtype=np.float64)
            )
        if self.low.shape != (3,) or self.high.shape != (3,):
            raise ValueError("a box needs three low and three high values")
        if not (self.low < self.high).all():
            raise ValueError(f"box low {self.low} is not below high {self.high}")

    @property
    def center(self) -> np.ndarray:
        return (self.low + self.high) / 2


# In front of a standing user at chest height, in OpenXR axes (Y up, -Z forward).
# Origin on the floor: a tracking session of its own uses the STAGE space.
DEFAULT_WORKSPACE = Box(low=(-0.4, 0.7, -0.75), high=(0.4, 1.5, -0.05))
# The same box with the origin at the head: --headset tracks in the display
# session, whose space is LOCAL.
HEADSET_WORKSPACE = Box(low=(-0.4, -0.9, -0.75), high=(0.4, -0.1, -0.05))


@dataclass(frozen=True)
class _Anchor:
    """Where the device and the target were when an absolute input took over."""

    device_position: np.ndarray
    device_rotation: Rotation
    target_position: np.ndarray
    target_rotation: Rotation


class GripperState:
    """The target and which of ``modes`` drives it. Starts on the first mode,
    at the centre of ``workspace``, level, open."""

    def __init__(self, modes: Sequence[str], workspace: Box = DEFAULT_WORKSPACE):
        if not modes:
            raise ValueError("a gripper needs at least one mode")
        self.modes = tuple(modes)
        self.mode = self.modes[0]
        self.workspace = workspace
        self.position = workspace.center
        self.rotation = Rotation.identity()
        self.opening = 1.0  # 0 closed .. 1 open
        # None: follow() copies the device pose. Set by the first follow() after
        # a switch, from then on follow() applies the device's motion since.
        self._anchor: _Anchor | None = None
        self._anchor_due = False

    @property
    def orientation_xyzw(self) -> np.ndarray:
        return self.rotation.as_quat()

    def switch(self, mode: str) -> None:
        """Hand the target to ``mode`` where it is. The current mode: no change."""
        if mode not in self.modes:
            raise ValueError(f"no mode {mode!r}; choose from: {', '.join(self.modes)}")
        if mode == self.mode:
            return
        self.mode = mode
        self._anchor_due = True

    def cycle(self) -> None:
        """Switch to the mode after the current one, wrapping around."""
        index = self.modes.index(self.mode)
        self.switch(self.modes[(index + 1) % len(self.modes)])

    def follow(self, position, orientation_xyzw) -> None:
        """An absolute input's pose this frame."""
        device_position = np.asarray(position, dtype=np.float64)
        device_rotation = Rotation.from_quat(np.asarray(orientation_xyzw, np.float64))
        if self._anchor_due:
            self._anchor = _Anchor(
                device_position, device_rotation, self.position, self.rotation
            )
            self._anchor_due = False
        anchor = self._anchor
        if anchor is None:
            self.position, self.rotation = device_position, device_rotation
            return
        self.position = anchor.target_position + (
            device_position - anchor.device_position
        )
        turned = device_rotation * anchor.device_rotation.inv()
        self.rotation = turned * anchor.target_rotation

    def integrate(self, ee_delta, dt: float) -> None:
        """An incremental input's command: ``[vx, vy, vz, wx, wy, wz]`` per second.

        The position stops at the workspace faces. A target that starts outside
        (an absolute input left it there) may come back in but go no further out.
        """
        delta = np.asarray(ee_delta, dtype=np.float64)
        low = np.minimum(self.workspace.low, self.position)
        high = np.maximum(self.workspace.high, self.position)
        self.position = np.clip(self.position + delta[:3] * dt, low, high)
        # Left-multiplied: the command turns the target about the frame's axes.
        self.rotation = Rotation.from_rotvec(delta[3:] * dt) * self.rotation

    def command(self, gripper_command: float) -> None:
        """A gripper command: -1 closed .. +1 open."""
        self.opening = float(np.clip((gripper_command + 1.0) / 2.0, 0.0, 1.0))
