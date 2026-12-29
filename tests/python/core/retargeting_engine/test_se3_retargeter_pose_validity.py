# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for controller and hand pose validity handling in the Se3 retargeters.

A connected controller can report an invalid grip pose (e.g. resting on a
table with pose tracking lost): the ControllerInput group is present (not
``is_none``) but ``grip_is_valid`` is False and the orientation is a
zero-norm quaternion. Regression: Se3AbsRetargeter/Se3RelRetargeter used to
feed that quaternion to ``Rotation.from_quat``, raising
``ValueError: Found zero norm quaternions in `quat`.`` and killing the
retargeting pipeline.

An active hand can likewise carry invalid joints: the HandInput group is
present but ``joint_valid`` is False for a joint whose orientation is a
zero-norm quaternion. Se3RelRetargeter read those joints without checking.
"""

import numpy as np
import numpy.testing as npt
import pytest

from isaaccapture.retargeting_engine.interface import (
    ComputeContext,
    ExecutionEvents,
    ExecutionState,
    OptionalTensorGroup,
    TensorGroup,
)
from isaaccapture.retargeting_engine.interface.retargeter_core_types import GraphTime
from isaaccapture.retargeting_engine.interface.tensor_group_type import (
    OptionalTensorGroupType,
)
from isaaccapture.retargeting_engine.tensor_types import (
    ControllerInputIndex,
    HandInputIndex,
    HandJointIndex,
)

from isaaccapture.retargeters import (
    Se3AbsRetargeter,
    Se3RelRetargeter,
    Se3RetargeterConfig,
)

_DEVICE = "controller_right"
_HAND_DEVICE = "hand_right"
_NUM_HAND_JOINTS = len(HandJointIndex)


def _make_context() -> ComputeContext:
    return ComputeContext(
        graph_time=GraphTime(sim_time_ns=0, real_time_ns=0),
        execution_events=ExecutionEvents(
            reset=False, execution_state=ExecutionState.RUNNING
        ),
    )


def _build_io(retargeter):
    """Build inputs/outputs for a retargeter, using OptionalTensorGroup for optional specs."""
    inputs = {}
    for k, v in retargeter.input_spec().items():
        if isinstance(v, OptionalTensorGroupType):
            inputs[k] = OptionalTensorGroup(v)
        else:
            inputs[k] = TensorGroup(v)
    outputs = {}
    for k, v in retargeter.output_spec().items():
        if isinstance(v, OptionalTensorGroupType):
            outputs[k] = OptionalTensorGroup(v)
        else:
            outputs[k] = TensorGroup(v)
    return inputs, outputs


def _fill_controller(group, *, grip_valid: bool, position=(0.0, 0.0, 0.0)) -> None:
    """Populate a present ControllerInput group.

    When *grip_valid* is False the orientation is the zero-norm quaternion a
    real ControllersSource emits for a connected controller whose pose
    tracking is lost.
    """
    orientation = (
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if grip_valid
        else np.zeros(4, dtype=np.float32)
    )
    group[ControllerInputIndex.GRIP_POSITION] = np.asarray(position, dtype=np.float32)
    group[ControllerInputIndex.GRIP_ORIENTATION] = orientation
    group[ControllerInputIndex.GRIP_IS_VALID] = grip_valid


def _fill_hand(group, *, invalid_joints=(), position=(0.0, 0.0, 0.0)) -> None:
    """Populate a present HandInput group with every joint at *position*.

    Joints in *invalid_joints* are flagged invalid and carry the all-zero pose,
    including a zero-norm orientation, of a joint that was not located.
    """
    positions = np.tile(np.asarray(position, dtype=np.float32), (_NUM_HAND_JOINTS, 1))
    orientations = np.tile(
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (_NUM_HAND_JOINTS, 1)
    )
    valid = np.ones(_NUM_HAND_JOINTS, dtype=np.uint8)
    for joint in invalid_joints:
        positions[joint] = 0.0
        orientations[joint] = 0.0
        valid[joint] = 0
    group[HandInputIndex.JOINT_POSITIONS] = positions
    group[HandInputIndex.JOINT_ORIENTATIONS] = orientations
    group[HandInputIndex.JOINT_RADII] = np.zeros(_NUM_HAND_JOINTS, dtype=np.float32)
    group[HandInputIndex.JOINT_VALID] = valid


class TestSe3AbsRetargeterPoseValidity:
    @pytest.fixture()
    def retargeter(self):
        cfg = Se3RetargeterConfig(input_device=_DEVICE)
        return Se3AbsRetargeter(cfg, name="se3abs")

    def test_invalid_grip_holds_last_pose(self, retargeter):
        """Present-but-invalid grip must not raise and must hold the last pose."""
        inputs, outputs = _build_io(retargeter)
        stale = np.array([1.0, 2.0, 3.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        retargeter._last_pose = stale.copy()

        _fill_controller(inputs[_DEVICE], grip_valid=False)
        retargeter.compute(inputs, outputs, _make_context())

        pose = np.from_dlpack(outputs["ee_pose"][0])
        npt.assert_array_almost_equal(pose, stale)

    def test_valid_grip_after_invalid_resumes(self, retargeter):
        """Retargeting must resume normally once the grip pose is valid again."""
        inputs, outputs = _build_io(retargeter)

        _fill_controller(inputs[_DEVICE], grip_valid=False)
        retargeter.compute(inputs, outputs, _make_context())

        _fill_controller(inputs[_DEVICE], grip_valid=True, position=(0.1, 0.2, 0.3))
        retargeter.compute(inputs, outputs, _make_context())

        pose = np.from_dlpack(outputs["ee_pose"][0])
        npt.assert_array_almost_equal(pose[:3], [0.1, 0.2, 0.3])


class TestSe3AbsRetargeterHandWristValidity:
    """An active hand whose wrist joint is invalid must not move the pose to the origin."""

    _TRACKED = (0.3, 1.1, -0.4)
    _MOVED = (0.5, 0.5, 0.5)

    def _tracked_then_invalid(self, retargeter, invalid_joints):
        """The poses emitted for a tracked frame, then for a moved hand with *invalid_joints*."""
        inputs, outputs = _build_io(retargeter)

        _fill_hand(inputs[_HAND_DEVICE], position=self._TRACKED)
        retargeter.compute(inputs, outputs, _make_context())
        tracked = np.from_dlpack(outputs["ee_pose"][0]).copy()

        _fill_hand(
            inputs[_HAND_DEVICE], invalid_joints=invalid_joints, position=self._MOVED
        )
        retargeter.compute(inputs, outputs, _make_context())
        return tracked, np.from_dlpack(outputs["ee_pose"][0]).copy()

    @pytest.mark.parametrize(
        ("use_wrist_position", "use_wrist_rotation"),
        [(True, False), (False, True), (True, True)],
    )
    def test_invalid_wrist_holds_last_pose(
        self, use_wrist_position, use_wrist_rotation
    ):
        cfg = Se3RetargeterConfig(
            input_device=_HAND_DEVICE,
            use_wrist_position=use_wrist_position,
            use_wrist_rotation=use_wrist_rotation,
        )
        tracked, held = self._tracked_then_invalid(
            Se3AbsRetargeter(cfg, name="se3abs_hand"), [HandJointIndex.WRIST]
        )

        npt.assert_array_almost_equal(tracked[:3], self._TRACKED)
        npt.assert_array_almost_equal(held, tracked)

    def test_invalid_wrist_and_fingertip_holds_last_pose(self):
        """A missing fingertip falls back to the wrist, so an invalid wrist holds."""
        cfg = Se3RetargeterConfig(
            input_device=_HAND_DEVICE,
            use_wrist_position=False,
            use_wrist_rotation=False,
        )
        tracked, held = self._tracked_then_invalid(
            Se3AbsRetargeter(cfg, name="se3abs_hand_tips"),
            [HandJointIndex.WRIST, HandJointIndex.THUMB_TIP],
        )

        npt.assert_array_almost_equal(held, tracked)

    def test_unused_invalid_wrist_does_not_hold(self):
        """With both fingertips valid and the wrist unused, the pose follows the hand."""
        cfg = Se3RetargeterConfig(
            input_device=_HAND_DEVICE,
            use_wrist_position=False,
            use_wrist_rotation=False,
        )
        _, pose = self._tracked_then_invalid(
            Se3AbsRetargeter(cfg, name="se3abs_hand_tips"), [HandJointIndex.WRIST]
        )

        npt.assert_array_almost_equal(pose[:3], self._MOVED)


class TestSe3RelRetargeterPoseValidity:
    @pytest.fixture()
    def retargeter(self):
        cfg = Se3RetargeterConfig(input_device=_DEVICE)
        return Se3RelRetargeter(cfg, name="se3rel")

    def test_invalid_grip_emits_zero_delta(self, retargeter):
        """Present-but-invalid grip must not raise and must emit a zero delta."""
        inputs, outputs = _build_io(retargeter)

        # Establish a baseline with a valid frame first.
        _fill_controller(inputs[_DEVICE], grip_valid=True)
        retargeter.compute(inputs, outputs, _make_context())

        _fill_controller(inputs[_DEVICE], grip_valid=False)
        retargeter.compute(inputs, outputs, _make_context())

        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))

    def test_recovery_rebaselines_without_jump(self, retargeter):
        """The first valid frame after an invalid stretch must not emit a jump."""
        inputs, outputs = _build_io(retargeter)

        _fill_controller(inputs[_DEVICE], grip_valid=True)
        retargeter.compute(inputs, outputs, _make_context())

        _fill_controller(inputs[_DEVICE], grip_valid=False)
        retargeter.compute(inputs, outputs, _make_context())

        # Controller re-tracks far from the pre-loss baseline.
        _fill_controller(inputs[_DEVICE], grip_valid=True, position=(1.0, 1.0, 1.0))
        retargeter.compute(inputs, outputs, _make_context())

        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))

    def test_invalid_grip_clears_smoothing_state(self, retargeter):
        """Pre-loss motion must not bleed into the output after recovery.

        The smoothed-delta EMA buffers must be cleared when the grip pose
        goes invalid; otherwise the second valid frame after recovery blends
        against stale pre-loss motion.
        """
        inputs, outputs = _build_io(retargeter)

        # Baseline, then a large motion so the smoothing buffers are nonzero.
        _fill_controller(inputs[_DEVICE], grip_valid=True)
        retargeter.compute(inputs, outputs, _make_context())
        _fill_controller(inputs[_DEVICE], grip_valid=True, position=(0.2, 0.2, 0.2))
        retargeter.compute(inputs, outputs, _make_context())

        _fill_controller(inputs[_DEVICE], grip_valid=False)
        retargeter.compute(inputs, outputs, _make_context())

        # Recovery: first valid frame rebaselines, second is stationary and
        # must emit zero — any residual comes from stale smoothing state.
        _fill_controller(inputs[_DEVICE], grip_valid=True, position=(0.5, 0.5, 0.5))
        retargeter.compute(inputs, outputs, _make_context())
        _fill_controller(inputs[_DEVICE], grip_valid=True, position=(0.5, 0.5, 0.5))
        retargeter.compute(inputs, outputs, _make_context())

        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))


class TestSe3RelRetargeterHandJointValidity:
    @pytest.fixture()
    def retargeter(self):
        cfg = Se3RetargeterConfig(input_device=_HAND_DEVICE)
        return Se3RelRetargeter(cfg, name="se3rel_hand")

    def test_invalid_wrist_emits_zero_delta(self, retargeter):
        """An active hand with an invalid wrist must not raise and must emit a zero delta."""
        inputs, outputs = _build_io(retargeter)

        _fill_hand(inputs[_HAND_DEVICE])
        retargeter.compute(inputs, outputs, _make_context())

        _fill_hand(inputs[_HAND_DEVICE], invalid_joints=[HandJointIndex.WRIST])
        retargeter.compute(inputs, outputs, _make_context())

        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))

    def test_wrist_recovery_rebaselines_without_jump(self, retargeter):
        """The first valid frame after an invalid wrist must not emit a jump."""
        inputs, outputs = _build_io(retargeter)

        _fill_hand(inputs[_HAND_DEVICE])
        retargeter.compute(inputs, outputs, _make_context())

        _fill_hand(inputs[_HAND_DEVICE], invalid_joints=[HandJointIndex.WRIST])
        retargeter.compute(inputs, outputs, _make_context())

        # Hand re-tracks far from the pre-loss baseline.
        _fill_hand(inputs[_HAND_DEVICE], position=(1.0, 1.0, 1.0))
        retargeter.compute(inputs, outputs, _make_context())

        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))

    @pytest.mark.parametrize(
        "invalid_joints",
        [
            [HandJointIndex.THUMB_TIP],
            [HandJointIndex.INDEX_TIP],
            [HandJointIndex.THUMB_TIP, HandJointIndex.INDEX_TIP],
        ],
    )
    def test_invalid_fingertip_falls_back_to_wrist(self, invalid_joints):
        """An invalid fingertip must not raise; the delta comes from the wrist."""
        cfg = Se3RetargeterConfig(
            input_device=_HAND_DEVICE,
            use_wrist_position=False,
            use_wrist_rotation=False,
        )
        retargeter = Se3RelRetargeter(cfg, name="se3rel_hand_tips")
        inputs, outputs = _build_io(retargeter)

        _fill_hand(inputs[_HAND_DEVICE])
        retargeter.compute(inputs, outputs, _make_context())

        _fill_hand(
            inputs[_HAND_DEVICE],
            invalid_joints=invalid_joints,
            position=(0.1, 0.0, 0.0),
        )
        retargeter.compute(inputs, outputs, _make_context())

        # The wrist moved 0.1 m along x and did not rotate.
        expected = cfg.alpha_pos * 0.1 * cfg.delta_pos_scale_factor
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, [expected, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_invalid_wrist_on_the_first_frame_waits_for_a_baseline(self, retargeter):
        """A hand that starts with an invalid wrist must not raise or jump once it is located."""
        cfg = retargeter._config
        inputs, outputs = _build_io(retargeter)

        _fill_hand(inputs[_HAND_DEVICE], invalid_joints=[HandJointIndex.WRIST])
        retargeter.compute(inputs, outputs, _make_context())
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))

        # The first located wrist has no previous sample to move from.
        _fill_hand(inputs[_HAND_DEVICE], position=(1.0, 1.0, 1.0))
        retargeter.compute(inputs, outputs, _make_context())
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))

        _fill_hand(inputs[_HAND_DEVICE], position=(1.1, 1.0, 1.0))
        retargeter.compute(inputs, outputs, _make_context())
        expected = cfg.alpha_pos * 0.1 * cfg.delta_pos_scale_factor
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, [expected, 0.0, 0.0, 0.0, 0.0, 0.0])


class TestSe3RelRetargeterFingertipOnlyWristValidity:
    """Fingertip-only tracking, as ``run_rel_example()`` configures it, does not use the wrist."""

    @pytest.fixture()
    def cfg(self):
        return Se3RetargeterConfig(
            input_device=_HAND_DEVICE,
            use_wrist_position=False,
            use_wrist_rotation=False,
        )

    @pytest.fixture()
    def retargeter(self, cfg):
        return Se3RelRetargeter(cfg, name="se3rel_hand_tips")

    def test_invalid_wrist_does_not_interrupt_fingertip_tracking(self, cfg, retargeter):
        """Neither the invalid-wrist frame nor the recovery frame may lose the fingertip motion."""
        inputs, outputs = _build_io(retargeter)

        _fill_hand(inputs[_HAND_DEVICE])
        retargeter.compute(inputs, outputs, _make_context())

        # Both fingertips move 0.1 m along x while the wrist is not located.
        _fill_hand(
            inputs[_HAND_DEVICE],
            invalid_joints=[HandJointIndex.WRIST],
            position=(0.1, 0.0, 0.0),
        )
        retargeter.compute(inputs, outputs, _make_context())
        smoothed = cfg.alpha_pos * 0.1
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(
            delta, [smoothed * cfg.delta_pos_scale_factor, 0.0, 0.0, 0.0, 0.0, 0.0]
        )

        # The wrist is back and the fingertips move another 0.1 m.
        _fill_hand(inputs[_HAND_DEVICE], position=(0.2, 0.0, 0.0))
        retargeter.compute(inputs, outputs, _make_context())
        smoothed = cfg.alpha_pos * 0.1 + (1 - cfg.alpha_pos) * smoothed
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(
            delta, [smoothed * cfg.delta_pos_scale_factor, 0.0, 0.0, 0.0, 0.0, 0.0]
        )

    def test_wrist_fallback_needs_two_consecutive_valid_wrist_samples(
        self, cfg, retargeter
    ):
        """A fingertip lost right after the wrist was invalid has no wrist delta to fall back to."""
        inputs, outputs = _build_io(retargeter)

        _fill_hand(inputs[_HAND_DEVICE])
        retargeter.compute(inputs, outputs, _make_context())

        _fill_hand(inputs[_HAND_DEVICE], invalid_joints=[HandJointIndex.WRIST])
        retargeter.compute(inputs, outputs, _make_context())

        # The thumb tip drops out as the wrist returns far from where it was
        # last located. The wrist was invalid in the previous frame, so there
        # is nothing to measure its motion against.
        _fill_hand(
            inputs[_HAND_DEVICE],
            invalid_joints=[HandJointIndex.THUMB_TIP],
            position=(1.0, 1.0, 1.0),
        )
        retargeter.compute(inputs, outputs, _make_context())
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, np.zeros(6))

        # With two valid wrist samples the fallback applies again.
        _fill_hand(
            inputs[_HAND_DEVICE],
            invalid_joints=[HandJointIndex.THUMB_TIP],
            position=(1.1, 1.0, 1.0),
        )
        retargeter.compute(inputs, outputs, _make_context())
        expected = cfg.alpha_pos * 0.1 * cfg.delta_pos_scale_factor
        delta = np.from_dlpack(outputs["ee_delta"][0])
        npt.assert_array_almost_equal(delta, [expected, 0.0, 0.0, 0.0, 0.0, 0.0])
