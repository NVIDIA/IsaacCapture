# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interpolate a named hand posture from the controller's trigger value."""

import numpy as np

from isaaccapture.retargeters import JointRateLimiter
from isaaccapture.retargeting_engine.interface import BaseRetargeter
from isaaccapture.retargeting_engine.interface.tensor_group_type import (
    OptionalType,
    TensorGroupType,
)
from isaaccapture.retargeting_engine.tensor_types import (
    ControllerInput,
    ControllerInputIndex,
    FloatType,
)


class ControllerPostureRetargeter(BaseRetargeter):
    """Produce trigger-scaled joint targets; rate limiting belongs downstream."""

    def __init__(self, name, input_device, joint_names, closed_posture):
        self._input_device = input_device
        self._joint_names = list(joint_names)
        self._closed = np.asarray(closed_posture, dtype=float)
        if (
            self._closed.shape != (len(self._joint_names),)
            or not np.isfinite(self._closed).all()
        ):
            raise ValueError("closed_posture must contain one finite value per joint")
        super().__init__(name=name)

    def input_spec(self):
        return {self._input_device: OptionalType(ControllerInput())}

    def output_spec(self):
        return {
            "joint_targets": OptionalType(
                TensorGroupType(
                    "joint_targets", [FloatType(name) for name in self._joint_names]
                )
            )
        }

    def _compute_fn(self, inputs, outputs, context):
        controller = inputs[self._input_device]
        targets = outputs["joint_targets"]
        targets.set_none()
        # Buttons remain usable when grip-pose tracking is occluded.
        if controller.is_none:
            return
        trigger = float(controller[ControllerInputIndex.TRIGGER_VALUE])
        if not np.isfinite(trigger):
            return
        for index, value in enumerate(np.clip(trigger, 0.0, 1.0) * self._closed):
            targets[index] = float(value)


class ControllerJointRateLimiter(JointRateLimiter):
    """Keep output absent until the official limiter has a valid target to emit."""

    def output_spec(self):
        return {"joint_targets": OptionalType(super().output_spec()["joint_targets"])}

    def _compute_fn(self, inputs, outputs, context):
        outputs["joint_targets"].set_none()
        super()._compute_fn(inputs, outputs, context)
