# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from repo_paths import repo_root

from isaaccapture.schema import (
    ControllerInputState,
    ControllerPose,
    ControllerSnapshot,
    HandJoints,
    HandPose,
    Point,
    Pose,
    Quaternion,
)
from isaaccapture.retargeting_engine.interface import (
    ComputeContext,
    ExecutionEvents,
    ExecutionState,
    TensorGroup,
)
from isaaccapture.retargeting_engine.interface.retargeter_core_types import GraphTime
from isaaccapture.retargeting_engine.tensor_types import HandJointIndex
from isaaccapture_examples.realhand_p7 import p7_bimanual_example as example


def execute(
    pipeline,
    mode,
    *,
    position=(0.25, 1.15, -0.40),
    rotation=None,
    absent=(),
    invalid=(),
    nonfinite=(),
    time_ns=1_000_000_000,
    reset=False,
    anchor=None,
):
    rotation = rotation or Rotation.identity()
    inputs = {}
    for leaf in pipeline.get_leaf_nodes():
        values = {}
        for name, spec in leaf.input_spec().items():
            group = TensorGroup(spec)
            if leaf.name == "world_T_anchor":
                group[0] = example.STAGE_TO_P7 if anchor is None else anchor
            else:
                point = np.asarray(position).copy()
                side = "left" if name.endswith("left") else "right"
                if side == "left":
                    point[0] *= -1
                quat = rotation.as_quat()
                if side in nonfinite:
                    quat[3] = np.nan
                if side in absent:
                    payload = None
                elif mode == "controller":
                    pose = ControllerPose(
                        Pose(Point(*point), Quaternion(*quat)), side not in invalid
                    )
                    state = ControllerInputState(
                        primary_click=False,
                        secondary_click=False,
                        thumbstick_click=False,
                        menu_click=False,
                        thumbstick_x=0.0,
                        thumbstick_y=0.0,
                        squeeze_value=0.0,
                        trigger_value=0.0,
                    )
                    payload = ControllerSnapshot(pose, pose, state)
                else:
                    joints = HandJoints()
                    joints.positions[:] = point
                    joints.orientations[:] = rotation.as_quat()
                    joints.radii[:] = 0.008
                    joints.is_valid[:] = 1
                    joints.is_valid[HandJointIndex.WRIST] = side not in invalid
                    joints.orientations[HandJointIndex.WRIST] = quat
                    payload = HandPose(joints)
                group[0] = payload
            values[name] = group
        inputs[leaf.name] = values
    context = ComputeContext(
        graph_time=GraphTime(sim_time_ns=time_ns, real_time_ns=time_ns),
        execution_events=ExecutionEvents(
            reset=reset, execution_state=ExecutionState.RUNNING
        ),
    )
    result = pipeline.execute_pipeline(inputs, context)
    return np.from_dlpack(result["action"][0]).copy(), tuple(result["arm_ready"])


@pytest.mark.parametrize("mode", ("controller", "handtracking"))
def test_stage_axes_yaw_and_bilateral_targets(mode):
    pipeline, order = example.build_pipeline(mode)
    assert len(order) == 14
    for position in ((0.25, 1.15, -0.40), (0.25, 1.35, -0.40), (0.25, 1.15, -0.60)):
        rotation = Rotation.from_euler("Y", 30, degrees=True)
        action, ready = execute(
            pipeline, mode, position=position, rotation=rotation, reset=True
        )
        assert ready == (True, True)
        np.testing.assert_allclose(
            action[:3], (-position[0], -position[2], position[1]), atol=1e-6
        )
        np.testing.assert_allclose(
            action[7:10], (position[0], -position[2], position[1]), atol=1e-6
        )
        expected_rotation = (
            Rotation.from_euler("X", 90, degrees=True).as_matrix()
            @ rotation.as_matrix()
            @ np.asarray(example._TOOL_FRAME).reshape(3, 3).T
        )
        np.testing.assert_allclose(
            Rotation.from_quat(action[10:14]).as_matrix(), expected_rotation, atol=1e-6
        )


@pytest.mark.parametrize("mode", ("controller", "handtracking"))
@pytest.mark.parametrize("fps", (30, 60, 90, 1000))
def test_motion_limits_use_elapsed_time(mode, fps):
    pipeline, _ = example.build_pipeline(mode)
    first, _ = execute(pipeline, mode)
    second, _ = execute(
        pipeline,
        mode,
        position=(0.25, 1.35, -0.40),
        rotation=Rotation.from_euler("Y", 30, degrees=True),
        time_ns=1_000_000_000 + round(1e9 / fps),
    )
    assert np.linalg.norm(second[7:10] - first[7:10]) == pytest.approx(
        0.25 / fps, abs=2e-7
    )
    delta = Rotation.from_quat(second[10:14]) * Rotation.from_quat(first[10:14]).inv()
    assert delta.magnitude() == pytest.approx(1.5 / fps, abs=3e-7)


@pytest.mark.parametrize("mode", ("controller", "handtracking"))
def test_external_anchor_and_reset_without_input(mode):
    pipeline, _ = example.build_pipeline(mode)
    anchor = np.eye(4, dtype=np.float32)
    anchor[:3, 3] = (0.1, 0.2, 0.3)
    action, _ = execute(pipeline, mode, anchor=anchor)
    np.testing.assert_allclose(action[7:10], (0.35, 1.35, -0.1), atol=1e-6)
    action, ready = execute(
        pipeline, mode, absent=("left", "right"), time_ns=1_020_000_000, reset=True
    )
    assert ready == (False, False)
    assert np.isnan(action).all()
    action, ready = execute(pipeline, mode, anchor=anchor, time_ns=1_040_000_000)
    assert ready == (True, True)
    np.testing.assert_allclose(action[7:10], (0.35, 1.35, -0.1), atol=1e-6)


@pytest.mark.parametrize("mode", ("controller", "handtracking"))
@pytest.mark.parametrize("late_side", ("left", "right"))
def test_each_arm_latches_its_first_valid_pose_after_startup(mode, late_side):
    pipeline, _ = example.build_pipeline(mode)
    action, ready = execute(pipeline, mode, absent=("left", "right"))
    assert ready == (False, False)
    assert np.isnan(action).all()

    late_index = 0 if late_side == "left" else 1
    sign = -1 if late_side == "left" else 1
    action, ready = execute(pipeline, mode, invalid=(late_side,), time_ns=1_016_666_667)
    assert ready[late_index] is False
    assert ready[1 - late_index] is True
    np.testing.assert_allclose(
        action.reshape(2, 7)[1 - late_index, :3], (-sign * 0.25, 0.40, 1.15), atol=1e-6
    )
    assert np.isnan(action.reshape(2, 7)[late_index]).all()

    action, ready = execute(
        pipeline, mode, position=(0.25, 1.35, -0.40), time_ns=1_033_333_333
    )
    assert ready == (True, True)
    poses = action.reshape(2, 7)
    np.testing.assert_allclose(
        poses[late_index, :3], (sign * 0.25, 0.40, 1.35), atol=1e-6
    )
    assert poses[1 - late_index, 2] == pytest.approx(1.15 + 0.25 / 60, abs=2e-7)


@pytest.mark.parametrize("mode", ("controller", "handtracking"))
@pytest.mark.parametrize("lost_side", ("left", "right"))
@pytest.mark.parametrize("loss", ("absent", "invalid", "nonfinite"))
def test_tracking_loss_freezes_rate_limited_motion_per_arm(mode, lost_side, loss):
    pipeline, _ = example.build_pipeline(mode)
    execute(pipeline, mode)
    position = (0.25, 1.35, -0.40)
    rotation = Rotation.from_euler("Y", 30, degrees=True)
    frame_ns = round(1e9 / 60)
    kwargs = {"position": position, "rotation": rotation}
    moving, _ = execute(pipeline, mode, time_ns=1_000_000_000 + frame_ns, **kwargs)
    lost_index = 0 if lost_side == "left" else 1
    peer = 1 - lost_index
    moving = moving.reshape(2, 7)
    assert moving[lost_index, 2] == pytest.approx(1.15 + 0.25 / 60, abs=2e-7)
    for frame in (2, 3, 4):
        action, ready = execute(
            pipeline,
            mode,
            time_ns=1_000_000_000 + frame * frame_ns,
            **{loss: (lost_side,)},
            **kwargs,
        )
        assert ready == (True, True)  # Held targets are still usable.
        poses = action.reshape(2, 7)
        np.testing.assert_array_equal(poses[lost_index], moving[lost_index])
        assert poses[peer, 2] == pytest.approx(1.15 + frame * 0.25 / 60, abs=2e-7)

    action, _ = execute(pipeline, mode, time_ns=1_000_000_000 + 5 * frame_ns, **kwargs)
    recovered = action.reshape(2, 7)[lost_index]
    assert recovered[2] - moving[lost_index, 2] == pytest.approx(
        4 * 0.25 / 60, abs=2e-7
    )
    delta = (
        Rotation.from_quat(recovered[3:])
        * Rotation.from_quat(moving[lost_index, 3:]).inv()
    )
    assert delta.magnitude() == pytest.approx(4 * 1.5 / 60, abs=3e-7)


@pytest.mark.parametrize("mode", ("controller", "handtracking"))
@pytest.mark.parametrize("flag", ("--help", "--dry-run"))
def test_command_outside_checkout(mode, flag, tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (
            str(repo_root() / "examples/devices/realhand_p7/python"),
            env.get("PYTHONPATH", ""),
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "isaaccapture_examples.realhand_p7.p7_bimanual_example",
            "--input-mode",
            mode,
            flag,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,  # Assert below so failures include the child's stderr.
    )
    assert result.returncode == 0, result.stderr


def test_rejects_nonstandard_device_mode():
    with pytest.raises(ValueError, match="Unknown input mode"):
        example.build_pipeline("raw_glove")
