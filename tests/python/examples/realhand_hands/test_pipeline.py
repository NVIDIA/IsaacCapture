# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import numpy as np
import pytest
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
from isaaccapture_examples.realhand_hands.hand_example import build_pipeline
from isaaccapture_examples.realhand_hands._profiles import get_realhand_profile
from _samples import human_sample


def execute(
    pipeline,
    mode,
    *,
    triggers=(0.0, 0.0),
    grip_valid=True,
    curl=0.0,
    absent=(),
    reset=False,
    time_ns=1_000_000_000,
):
    inputs = {}
    for leaf in pipeline.get_leaf_nodes():
        values = {}
        for name, spec in leaf.input_spec().items():
            group = TensorGroup(spec)
            side = "left" if name.endswith("left") else "right"
            if side in absent:
                payload = None
            elif mode == "controller":
                pose = ControllerPose(
                    Pose(Point(0, 0, 0), Quaternion(0, 0, 0, 1)), grip_valid
                )
                state = ControllerInputState(
                    primary_click=False,
                    secondary_click=False,
                    thumbstick_click=False,
                    menu_click=False,
                    thumbstick_x=0.0,
                    thumbstick_y=0.0,
                    squeeze_value=0.0,
                    trigger_value=triggers[0 if side == "left" else 1],
                )
                payload = ControllerSnapshot(pose, pose, state)
            else:
                sample = human_sample(side, curl)
                joints = HandJoints()
                joints.positions[:] = [j["position"] for j in sample["joints"]]
                joints.orientations[:] = [j["orientation"] for j in sample["joints"]]
                joints.radii[:] = 0.008
                joints.is_valid[:] = 1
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
    return {
        key: None if group.is_none else np.asarray([float(value) for value in group])
        for key, group in pipeline.execute_pipeline(inputs, context).items()
    }


@pytest.mark.parametrize("model", ("l6", "o6", "l20"))
@pytest.mark.parametrize("mode", ("controller", "handtracking"))
def test_graph_is_standalone_and_outputs_only_fingers(model, mode):
    pipeline = build_pipeline(mode, model)
    result = execute(pipeline, mode)
    assert set(result) == {"left_hand", "right_hand"}
    profile = get_realhand_profile(model)
    for side in ("left", "right"):
        assert result[f"{side}_hand"].shape == (len(profile.joint_names(side)),)
        assert np.all(np.isfinite(result[f"{side}_hand"]))
    source_names = {leaf.name for leaf in pipeline.get_leaf_nodes()}
    assert source_names == ({"controllers"} if mode == "controller" else {"hands"})


@pytest.mark.parametrize("model", ("l6", "o6", "l20"))
def test_trigger_side_independence_invalid_pose_and_reset(model):
    pipeline = build_pipeline("controller", model)
    first = execute(pipeline, "controller", triggers=(1.0, 0.0))
    lost = execute(
        pipeline,
        "controller",
        triggers=(0.0, 1.0),
        grip_valid=False,
        time_ns=1_020_000_000,
    )
    assert np.max(first["left_hand"]) > 0.5
    np.testing.assert_allclose(first["right_hand"], 0.0)
    assert np.max(first["left_hand"] - lost["left_hand"]) == pytest.approx(0.03)
    assert np.max(lost["right_hand"]) == pytest.approx(0.03)
    reset = execute(
        pipeline,
        "controller",
        absent=("left", "right"),
        reset=True,
        time_ns=1_040_000_000,
    )
    assert reset == {"left_hand": None, "right_hand": None}


@pytest.mark.parametrize("model", ("l6", "o6", "l20"))
@pytest.mark.parametrize("late_side", ("left", "right"))
def test_controller_startup_waits_for_first_valid_trigger_per_hand(model, late_side):
    pipeline = build_pipeline("controller", model)
    late = f"{late_side}_hand"
    other = "right_hand" if late_side == "left" else "left_hand"
    initial = execute(pipeline, "controller", absent=("left", "right"))
    assert initial == {"left_hand": None, "right_hand": None}

    invalid_triggers = (np.nan, 0.0) if late_side == "left" else (0.0, np.nan)
    initial = execute(
        pipeline, "controller", triggers=invalid_triggers, time_ns=1_016_666_667
    )
    assert initial[late] is None
    np.testing.assert_array_equal(initial[other], 0.0)

    first = execute(pipeline, "controller", triggers=(1.0, 1.0), time_ns=1_033_333_333)
    closed = [
        joint.trigger_closed for joint in get_realhand_profile(model).joints(late_side)
    ]
    np.testing.assert_allclose(first[late], closed)
    assert np.max(np.abs(first[other])) == pytest.approx(1.5 / 60, abs=3e-7)


@pytest.mark.parametrize("model", ("l6", "o6", "l20"))
@pytest.mark.parametrize("lost_side", ("left", "right"))
@pytest.mark.parametrize("invalid_trigger", (None, np.nan, np.inf))
def test_controller_dropout_freezes_in_progress_grasp(
    model, lost_side, invalid_trigger
):
    pipeline = build_pipeline("controller", model)
    execute(pipeline, "controller")
    frame_ns = round(1e9 / 60)
    moving = execute(
        pipeline, "controller", triggers=(1.0, 1.0), time_ns=1_000_000_000 + frame_ns
    )
    lost = f"{lost_side}_hand"
    other = "right_hand" if lost_side == "left" else "left_hand"
    assert np.max(np.abs(moving[lost])) == pytest.approx(1.5 / 60, abs=3e-7)
    kwargs = (
        {"absent": (lost_side,), "triggers": (1.0, 1.0)}
        if invalid_trigger is None
        else {
            "triggers": (invalid_trigger, 1.0)
            if lost_side == "left"
            else (1.0, invalid_trigger)
        }
    )
    for frame in (2, 3, 4):
        result = execute(
            pipeline, "controller", time_ns=1_000_000_000 + frame * frame_ns, **kwargs
        )
        np.testing.assert_array_equal(result[lost], moving[lost])
        assert np.max(np.abs(result[other])) == pytest.approx(
            frame * 1.5 / 60, abs=3e-7
        )

    recovered = execute(
        pipeline,
        "controller",
        triggers=(1.0, 1.0),
        time_ns=1_000_000_000 + 5 * frame_ns,
    )
    assert np.max(np.abs(recovered[lost] - moving[lost])) == pytest.approx(
        4 * 1.5 / 60, abs=3e-7
    )


@pytest.mark.parametrize("fps", (30, 60, 90, 1000))
def test_joint_velocity_limit_uses_graph_time(fps):
    pipeline = build_pipeline("controller", "l20")
    first = execute(pipeline, "controller")
    second = execute(
        pipeline,
        "controller",
        triggers=(1.0, 1.0),
        time_ns=1_000_000_000 + round(1e9 / fps),
    )
    for side in first:
        assert np.max(np.abs(second[side] - first[side])) == pytest.approx(
            1.5 / fps, abs=3e-7
        )


@pytest.mark.parametrize("model", ("l6", "o6", "l20"))
@pytest.mark.parametrize("mode", ("controller", "handtracking"))
def test_command_builds_without_other_realhand_packages(model, mode, tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (
            str(repo_root() / "examples/devices/realhand_hands/python"),
            env.get("PYTHONPATH", ""),
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "isaaccapture_examples.realhand_hands.hand_example",
            "--hand-model",
            model,
            "--input-mode",
            mode,
            "--dry-run",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,  # Assert below so failures include the child's stderr.
    )
    assert result.returncode == 0, result.stderr


def test_rejects_raw_glove_mode():
    with pytest.raises(ValueError, match="Unknown input mode"):
        build_pipeline("raw_glove", "l6")
