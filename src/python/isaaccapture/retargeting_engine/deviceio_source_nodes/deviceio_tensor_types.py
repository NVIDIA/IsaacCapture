# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
DeviceIO Tensor Types - payload handles from DeviceIO trackers.

These tensor types represent the encoded payloads returned by DeviceIO trackers.
Each carries a handle over the encoded payload, read directly through the schema
accessors. An inactive device arrives as None rather than as an empty handle.
"""

import warnings
from enum import IntEnum
from typing import Any
from ..interface.tensor_type import TensorType
from ..interface.tensor_group_type import TensorGroupType
from ..tensor_types.indices import _create_index_enum
from isaaccapture.schema import (
    HeadPose,
    HandPose,
    ControllerSnapshot,
    Generic3AxisPedalOutput,
    KeyboardOutput,
    SpaceMouseOutput,
    GamepadSnapshot,
    JointStateOutput,
    FullBodyPose,
    SomaBodyJointPoses,
    SomaBodyJointRotations,
    SomaHandJointPoses,
    SomaHandJointRotations,
    MessageChannelMessagesTracked,
    TactileDataArray,
    TactileLayoutMetadata,
    TactileMetadata,
)


class _PayloadTensorType(TensorType):
    """Carries one DeviceIO payload handle.

    Every payload validates the same way, so a subclass only names the schema class it
    accepts. The class itself is what distinguishes one payload from another --
    ``TensorType.is_compatible_with`` rejects a mismatch before it gets here.
    """

    #: Schema view class this tensor type accepts. Set by each subclass.
    _payload_cls: type

    def _check_instance_compatibility(self, other: TensorType) -> bool:
        if not isinstance(other, type(self)):
            raise TypeError(
                f"Expected {type(self).__name__}, got {type(other).__name__}"
            )
        return True

    def validate_value(self, value: Any) -> None:
        # None is how an inactive device arrives; only a wrong type is an error.
        if value is not None and not isinstance(value, self._payload_cls):
            raise TypeError(
                f"Expected {self._payload_cls.__name__} for '{self.name}', got {type(value).__name__}"
            )


class _RequiredPayloadTensorType(_PayloadTensorType):
    """Payload with no inactive state: a value is produced every frame, so None is an error.

    Subclass this rather than ``_PayloadTensorType`` when the source always has something
    to report -- a constant stand-in for "nothing happened" counts. Consumers of such a
    slot are written without a None branch, so letting one through moves the failure to
    whichever of them dereferences it first.
    """

    def validate_value(self, value: Any) -> None:
        if value is None:
            raise TypeError(
                f"Expected {self._payload_cls.__name__} for '{self.name}', got None"
            )
        super().validate_value(value)


class HeadPoseTrackedType(_PayloadTensorType):
    """HeadPose payload from DeviceIO HeadTracker."""

    _payload_cls = HeadPose


class HandPoseTrackedType(_PayloadTensorType):
    """HandPose payload from DeviceIO HandTracker."""

    _payload_cls = HandPose


class ControllerSnapshotTrackedType(_PayloadTensorType):
    """ControllerSnapshot payload from DeviceIO ControllerTracker."""

    _payload_cls = ControllerSnapshot


class Generic3AxisPedalOutputTrackedType(_PayloadTensorType):
    """Generic3AxisPedalOutput payload from DeviceIO Generic3AxisPedalTracker."""

    _payload_cls = Generic3AxisPedalOutput


class KeyboardOutputTrackedType(_PayloadTensorType):
    """KeyboardOutput payload from DeviceIO KeyboardTracker."""

    _payload_cls = KeyboardOutput


class SpaceMouseOutputTrackedType(_PayloadTensorType):
    """SpaceMouseOutput payload from DeviceIO SpaceMouseTracker."""

    _payload_cls = SpaceMouseOutput


class GamepadSnapshotTrackedType(_PayloadTensorType):
    """GamepadSnapshot payload from DeviceIO GamepadTracker."""

    _payload_cls = GamepadSnapshot


class JointStateOutputTrackedType(_PayloadTensorType):
    """JointStateOutput payload from DeviceIO JointStateTracker."""

    _payload_cls = JointStateOutput


class FullBodyPoseTrackedType(_PayloadTensorType):
    """FullBodyPose payload from DeviceIO FullBodyTracker.

    Vendor-agnostic: the full-body tracker produces the same FullBodyPose
    payload regardless of the live vendor (native XR, pushed tensor, ...).
    """

    _payload_cls = FullBodyPose


class SomaBodyJointRotationsTrackedType(_PayloadTensorType):
    """SomaBodyJointRotations payload from a generated SOMA body tracker."""

    _payload_cls = SomaBodyJointRotations


class SomaBodyJointPosesTrackedType(_PayloadTensorType):
    """SomaBodyJointPoses payload from a generated SOMA body tracker."""

    _payload_cls = SomaBodyJointPoses


class SomaHandJointRotationsTrackedType(_PayloadTensorType):
    """SomaHandJointRotations payload from a generated SOMA hand tracker."""

    _payload_cls = SomaHandJointRotations


class SomaHandJointPosesTrackedType(_PayloadTensorType):
    """SomaHandJointPoses payload from a generated SOMA hand tracker."""

    _payload_cls = SomaHandJointPoses


class TactileDataTrackedType(_PayloadTensorType):
    """TactileDataArray payload from DeviceIO TactileTracker."""

    _payload_cls = TactileDataArray


class TactileMetadataTrackedType(_PayloadTensorType):
    """TactileMetadata metadata from DeviceIO TactileTracker."""

    _payload_cls = TactileMetadata


class TactileLayoutMetadataTrackedType(_PayloadTensorType):
    """Layout alternatives from DeviceIO TactileLayoutTracker."""

    _payload_cls = TactileLayoutMetadata


class MessageChannelMessagesTrackedType(_RequiredPayloadTensorType):
    """MessageChannelMessagesTracked batch from DeviceIO MessageChannelTracker."""

    _payload_cls = MessageChannelMessagesTracked


class MessageChannelConnectionStatus(IntEnum):
    """Message channel connection states exposed by MessageChannelSource."""

    CONNECTING = 0
    CONNECTED = 1
    SHUTTING = 2
    DISCONNECTED = 3
    UNKNOWN = -1


class MessageChannelStatusType(_RequiredPayloadTensorType):
    """Enum status for message channel connectivity."""

    _payload_cls = MessageChannelConnectionStatus


def DeviceIOHeadPoseTracked() -> TensorGroupType:
    """Tracked head pose from DeviceIO HeadTracker.

    Contains:
        head_tracked: HeadPose handle, or None when inactive
    """
    return TensorGroupType("deviceio_head_pose", [HeadPoseTrackedType("head_tracked")])


def DeviceIOHandPoseTracked() -> TensorGroupType:
    """Tracked hand pose from DeviceIO HandTracker.

    Contains:
        hand_tracked: HandPose handle, or None when inactive
    """
    return TensorGroupType("deviceio_hand_pose", [HandPoseTrackedType("hand_tracked")])


def DeviceIOControllerSnapshotTracked() -> TensorGroupType:
    """Tracked controller snapshot from DeviceIO ControllerTracker.

    Contains:
        controller_tracked: ControllerSnapshot handle, or None when inactive
    """
    return TensorGroupType(
        "deviceio_controller_snapshot",
        [ControllerSnapshotTrackedType("controller_tracked")],
    )


def DeviceIOGeneric3AxisPedalOutputTracked() -> TensorGroupType:
    """Tracked pedal data from DeviceIO Generic3AxisPedalTracker.

    Contains:
        pedal_tracked: Generic3AxisPedalOutput handle, or None when inactive
    """
    return TensorGroupType(
        "deviceio_generic_3axis_pedal_output",
        [Generic3AxisPedalOutputTrackedType("pedal_tracked")],
    )


def DeviceIOKeyboardOutputTracked() -> TensorGroupType:
    """Tracked keyboard data from DeviceIO KeyboardTracker.

    Contains:
        keyboard_tracked: KeyboardOutput handle, or None when inactive
    """
    return TensorGroupType(
        "deviceio_keyboard_output",
        [KeyboardOutputTrackedType("keyboard_tracked")],
    )


def DeviceIOSpaceMouseOutputTracked() -> TensorGroupType:
    """Tracked SpaceMouse data from DeviceIO SpaceMouseTracker.

    Contains:
        spacemouse_tracked: SpaceMouseOutput handle, or None while the plugin is not pushing
    """
    return TensorGroupType(
        "deviceio_spacemouse_output",
        [SpaceMouseOutputTrackedType("spacemouse_tracked")],
    )


def DeviceIOGamepadSnapshotTracked() -> TensorGroupType:
    """Tracked gamepad snapshot from DeviceIO GamepadTracker.

    Contains:
        gamepad_tracked: GamepadSnapshot handle, or None while the plugin is not pushing
    """
    return TensorGroupType(
        "deviceio_gamepad_snapshot",
        [GamepadSnapshotTrackedType("gamepad_tracked")],
    )


def DeviceIOJointStateOutputTracked() -> TensorGroupType:
    """Tracked joint-state data from DeviceIO JointStateTracker.

    Contains:
        joint_state_tracked: JointStateOutput handle, or None when inactive
    """
    return TensorGroupType(
        "deviceio_joint_state_output",
        [JointStateOutputTrackedType("joint_state_tracked")],
    )


def DeviceIOFullBodyPoseTracked() -> TensorGroupType:
    """Tracked full body pose data from DeviceIO FullBodyTracker.

    Contains:
        full_body_tracked: FullBodyPose handle, or None when inactive
    """
    return TensorGroupType(
        "deviceio_full_body_pose",
        [FullBodyPoseTrackedType("full_body_tracked")],
    )


def DeviceIOSomaBodyJointRotationsTracked() -> TensorGroupType:
    """SOMA body controls, or None when the tracker is inactive."""
    return TensorGroupType(
        "deviceio_soma_body_joint_rotations",
        [SomaBodyJointRotationsTrackedType("soma_body_tracked")],
    )


def DeviceIOSomaBodyJointPosesTracked() -> TensorGroupType:
    """Evaluated SOMA body poses, or None when the tracker is inactive."""
    return TensorGroupType(
        "deviceio_soma_body_joint_poses",
        [SomaBodyJointPosesTrackedType("soma_body_tracked")],
    )


def DeviceIOSomaHandJointRotationsTracked() -> TensorGroupType:
    """SOMA hand controls, or None when the tracker is inactive."""
    return TensorGroupType(
        "deviceio_soma_hand_joint_rotations",
        [SomaHandJointRotationsTrackedType("soma_hand_tracked")],
    )


def DeviceIOSomaHandJointPosesTracked() -> TensorGroupType:
    """Evaluated SOMA hand poses, or None when the tracker is inactive."""
    return TensorGroupType(
        "deviceio_soma_hand_joint_poses",
        [SomaHandJointPosesTrackedType("soma_hand_tracked")],
    )


def DeviceIOTactileTracked(*, layout_metadata: bool = False) -> TensorGroupType:
    """Tracked tactile frame and its selected metadata type.

    Contains:
        tactile_tracked: TactileDataArray handle, or None when inactive
        tactile_metadata: Static metadata handle, or None until it arrives
    """
    metadata_type = (
        TactileLayoutMetadataTrackedType
        if layout_metadata
        else TactileMetadataTrackedType
    )
    return TensorGroupType(
        "deviceio_tactile",
        [
            TactileDataTrackedType("tactile_tracked"),
            metadata_type("tactile_metadata"),
        ],
    )


DeviceIOTactileIndex: Any = _create_index_enum(
    "DeviceIOTactileIndex", DeviceIOTactileTracked(), "tactile_"
)


def DeviceIOMessageChannelMessagesTracked() -> TensorGroupType:
    """Message batch from DeviceIO MessageChannelTracker."""
    return TensorGroupType(
        "deviceio_message_channel_messages_tracked",
        [MessageChannelMessagesTrackedType("messages_tracked")],
    )


def MessageChannelMessagesTrackedGroup() -> TensorGroupType:
    """Tracked batch of messages drained in one update."""
    return TensorGroupType(
        "message_channel_messages_tracked",
        [MessageChannelMessagesTrackedType("messages_tracked")],
    )


def MessageChannelStatusGroup() -> TensorGroupType:
    """Message channel connection status enum."""
    return TensorGroupType(
        "message_channel_status",
        [MessageChannelStatusType("status")],
    )


# Deprecated aliases resolved lazily via __getattr__ so accessing them emits a
# DeprecationWarning.
_DEPRECATED_ALIASES = {
    "FullBodyPosePicoTrackedType": "FullBodyPoseTrackedType",
    "DeviceIOFullBodyPosePicoTracked": "DeviceIOFullBodyPoseTracked",
}


def __getattr__(name: str):
    new_name = _DEPRECATED_ALIASES.get(name)
    if new_name is not None:
        warnings.warn(
            f"{name} is deprecated; use {new_name} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return globals()[new_name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
