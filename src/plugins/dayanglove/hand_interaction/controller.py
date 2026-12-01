# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate a pose source, finite-force hand backend and independent tactile map."""

from dataclasses import dataclass
import math

import numpy as np

from .pressure import ContactPressureMap
from .retarget import HandTargets, JointAngleRetargeter, TargetFilter


@dataclass(frozen=True)
class Workspace:
    minimum: tuple = (-0.45, -0.15, 0.80)
    maximum: tuple = (0.45, 0.15, 1.45)

    def __post_init__(self):
        low, high = np.asarray(self.minimum), np.asarray(self.maximum)
        if (
            low.shape != (3,)
            or high.shape != (3,)
            or not np.isfinite([low, high]).all()
            or np.any(low >= high)
        ):
            raise ValueError("Workspace must have finite, increasing xyz bounds")


class HandInteractionController:
    """An application-independent control loop; backend implements set_targets()."""

    def __init__(
        self,
        backend,
        wrist_position,
        *,
        workspace=None,
        retargeter=None,
        pressure_map=None,
    ):
        self.backend = backend
        self.workspace = workspace or Workspace()
        self.retargeter = retargeter or JointAngleRetargeter()
        self.pressure_map = pressure_map or ContactPressureMap()
        self.filter = TargetFilter()
        self.wrist_position = np.asarray(wrist_position, dtype=float).copy()
        if (
            self.wrist_position.shape != (3,)
            or not np.isfinite(self.wrist_position).all()
        ):
            raise ValueError("Expected finite wrist position")
        self.signal_valid = False
        self.status = "Waiting for right-hand UDP"
        self.rejected_poses = 0

    def command(self, sample, dt, velocity=(0, 0, 0)):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        velocity = np.asarray(velocity, dtype=float)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("Expected finite xyz velocity")
        target = HandTargets.open()
        self.signal_valid = False
        if sample is not None and sample.joints21 is not None:
            try:
                target = self.retargeter.retarget(sample.joints21)
                self.signal_valid = True
                self.status = f"{'REPLAY' if sample.simulation else 'LIVE'} | {sample.glove_id} | {sample.pose_source}"
            except ValueError:
                self.rejected_poses += 1
                self.status = "Invalid joint geometry; opening hand"
        elif sample is not None:
            self.status = "Tactile received; pose invalid; opening hand"
        else:
            self.status = "Right-hand signal stale; opening hand"
        self.wrist_position = np.clip(
            self.wrist_position + velocity * dt,
            self.workspace.minimum,
            self.workspace.maximum,
        )
        filtered = self.filter.advance(target, dt)
        self.backend.set_targets(
            filtered.flexion, self.wrist_position, spread_5=filtered.spread
        )
        return filtered

    def pressure(self, state):
        if not self.signal_valid:
            return np.zeros(210)
        return self.pressure_map.project(
            state["contact_forces_n"], state.get("palm_contact_force_n", 0.0)
        )
