# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Anchored P7 dual-arm end-effector targets using official retargeters."""

import argparse
import time

import numpy as np
from scipy.spatial.transform import Rotation

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.retargeters import (
    EePoseRateLimiter,
    EePoseRateLimiterDisposition,
    EePoseRateLimiterStatusIndex,
    Se3AbsRetargeter,
    Se3RetargeterConfig,
)
from isaaccapture.retargeting_engine.deviceio_source_nodes import (
    ControllersSource,
    HandsSource,
)
from isaaccapture.retargeting_engine.interface import (
    BaseRetargeter,
    OptionalType,
    OutputCombiner,
    TensorGroup,
    TensorGroupType,
    ValueInput,
)
from isaaccapture.retargeting_engine.tensor_types import (
    BoolType,
    ControllerInputIndex,
    DLDataType,
    HandInputIndex,
    HandJointIndex,
    NDArrayType,
    TransformMatrix,
)
from isaaccapture.teleop_session_manager import TeleopSession, TeleopSessionConfig

# Stage +X/right, +Y/up, -Z/forward maps to P7 +X/right, +Y/forward, +Z/up.
STAGE_TO_P7 = np.asarray(
    ((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)), dtype=np.float32
)
_TOOL_FRAME = (0, -1, 0, -1, 0, 0, 0, 0, -1)
_FIELDS = ("pos_x", "pos_y", "pos_z", "quat_x", "quat_y", "quat_z", "quat_w")
ACTION_ORDER = tuple(f"{prefix}_{field}" for prefix in ("l", "r") for field in _FIELDS)
_SIDES = ("left", "right")


class _TrackedSe3AbsRetargeter(Se3AbsRetargeter):
    """Keep tracking loss distinct from a fresh end-effector target."""

    def __init__(self, config, name):
        self._device = config.input_device
        super().__init__(config, name)

    def output_spec(self):
        return {"ee_pose": OptionalType(super().output_spec()["ee_pose"])}

    def _compute_fn(self, inputs, outputs, context):
        sample = inputs[self._device]
        outputs["ee_pose"].set_none()
        if sample.is_none:
            return
        if self._device.startswith("controller"):
            if not sample[ControllerInputIndex.GRIP_IS_VALID]:
                return
            position = np.from_dlpack(sample[ControllerInputIndex.GRIP_POSITION])
            orientation = np.from_dlpack(sample[ControllerInputIndex.GRIP_ORIENTATION])
        else:
            wrist = HandJointIndex.WRIST
            if not np.from_dlpack(sample[HandInputIndex.JOINT_VALID])[wrist]:
                return
            position = np.from_dlpack(sample[HandInputIndex.JOINT_POSITIONS])[wrist]
            orientation = np.from_dlpack(sample[HandInputIndex.JOINT_ORIENTATIONS])[
                wrist
            ]
        if (
            np.isfinite(position).all()
            and np.isfinite(orientation).all()
            and np.linalg.norm(orientation) >= 1e-6
        ):
            super()._compute_fn(inputs, outputs, context)


class _P7Action(BaseRetargeter):
    """Pack the governed poses without exposing a target before each arm latches."""

    def __init__(self, limiter_outputs):
        self._limiter_outputs = limiter_outputs
        self._ready = [False, False]
        super().__init__("p7_action")

    def input_spec(self):
        return {
            f"{side}_{key}": self._limiter_outputs[key]
            for side in _SIDES
            for key in ("ee_pose", "ee_pose_status")
        }

    def output_spec(self):
        return {
            "action": TensorGroupType(
                "action",
                [
                    NDArrayType(
                        "action_flat", (len(ACTION_ORDER),), DLDataType.FLOAT, 32
                    )
                ],
            ),
            "arm_ready": TensorGroupType(
                "arm_ready", [BoolType(side) for side in _SIDES]
            ),
        }

    def _compute_fn(self, inputs, outputs, context):
        if context.execution_events.reset:
            self._ready[:] = (False, False)
        action = np.full((len(ACTION_ORDER),), np.nan, dtype=np.float32)
        for index, side in enumerate(_SIDES):
            status = inputs[f"{side}_ee_pose_status"]
            if status[EePoseRateLimiterStatusIndex.DISPOSITION] == (
                EePoseRateLimiterDisposition.LATCHED
            ):
                self._ready[index] = True
            if self._ready[index]:
                start = index * len(_FIELDS)
                action[start : start + len(_FIELDS)] = np.from_dlpack(
                    inputs[f"{side}_ee_pose"][0]
                )
            outputs["arm_ready"][index] = self._ready[index]
        outputs["action"][0] = action


def build_pipeline(mode: str):
    """Require the consuming environment's world_T_anchor at every graph step."""
    if mode not in ("controller", "handtracking"):
        raise ValueError(f"Unknown input mode: {mode}")
    source = (
        ControllersSource(name="controllers")
        if mode == "controller"
        else HandsSource(name="hands")
    )
    anchor = ValueInput("world_T_anchor", TransformMatrix())
    transformed = source.transformed(anchor.output(ValueInput.VALUE))
    rpy = Rotation.from_matrix(np.asarray(_TOOL_FRAME).reshape(3, 3).T).as_euler(
        "XYZ", degrees=True
    )
    action_inputs = {}
    for side in _SIDES:
        device = source.LEFT if side == "left" else source.RIGHT
        arm = _TrackedSe3AbsRetargeter(
            Se3RetargeterConfig(
                input_device=device,
                zero_out_xy_rotation=False,
                use_wrist_position=True,
                use_wrist_rotation=True,
                target_offset_roll=float(rpy[0]),
                target_offset_pitch=float(rpy[1]),
                target_offset_yaw=float(rpy[2]),
            ),
            name=f"p7_{side}_pose",
        ).connect({device: transformed.output(device)})
        limiter = EePoseRateLimiter(name=f"p7_{side}_rate")
        limited = limiter.connect({"ee_pose": arm.output("ee_pose")})
        for key in limiter.output_types():
            action_inputs[f"{side}_{key}"] = limited.output(key)
    action = _P7Action(limiter.output_types()).connect(action_inputs)
    return (
        OutputCombiner({key: action.output(key) for key in ("action", "arm_ready")}),
        list(ACTION_ORDER),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-mode", choices=("controller", "handtracking"), default="handtracking"
    )
    parser.add_argument(
        "--world-t-anchor",
        nargs=16,
        type=float,
        metavar="M",
        help="Row-major stage-to-P7-world matrix",
    )
    parser.add_argument("--duration", type=float, default=360.0)
    parser.add_argument(
        "--dry-run", action="store_true", help="Build the graph without OpenXR"
    )
    CloudXRLauncher.add_launcher_arguments(parser)
    args = parser.parse_args()
    pipeline, order = build_pipeline(args.input_mode)
    print(f"P7 end-effector targets: {order}")
    if args.dry_run:
        return
    anchor = TensorGroup(TransformMatrix())
    anchor[0] = (
        np.asarray(args.world_t_anchor, dtype=np.float32).reshape(4, 4)
        if args.world_t_anchor
        else STAGE_TO_P7
    )
    config = TeleopSessionConfig(app_name="RealHandP7", trackers=[], pipeline=pipeline)
    with CloudXRLauncher.launch_context(args), TeleopSession(config) as session:
        deadline = time.monotonic() + args.duration
        while time.monotonic() < deadline:
            result = session.step(
                external_inputs={"world_T_anchor": {ValueInput.VALUE: anchor}}
            )
            if session.frame_count % 60 == 0:
                poses = np.split(np.from_dlpack(result["action"][0]), 2)
                ready = result["arm_ready"]
                print(
                    {
                        side: np.round(pose, 3).tolist() if ready[index] else None
                        for index, (side, pose) in enumerate(zip(_SIDES, poses))
                    }
                )
            time.sleep(0.016)


if __name__ == "__main__":
    main()
