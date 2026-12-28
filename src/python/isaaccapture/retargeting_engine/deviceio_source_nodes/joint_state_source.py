# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint-State Source Node - DeviceIO to Retargeting Engine converter.

Converts raw ``JointStateOutput`` flatbuffer data (from a generic joint-space device such as a
leader arm or exoskeleton) into a name-keyed tensor group with one ``FloatType`` per joint
position, ready for consumption by ``JointStateRetargeter`` (or a ``TensorReorderer``) downstream.

The set of joints is fixed at construction (``joint_names``) so the retargeting graph has a static
input spec; the per-frame schema names are looked up against it, so wiring is order-independent.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from .interface import IDeviceIOSource
from ..interface.retargeter_core_types import RetargeterIO, RetargeterIOType
from ..interface.tensor_group import TensorGroup
from ..interface.tensor_group_type import OptionalType, TensorGroupType
from ..tensor_types import FloatType
from .deviceio_tensor_types import DeviceIOJointStateOutputTracked

if TYPE_CHECKING:
    from isaaccapture.deviceio import ITracker
    from isaaccapture.schema import JointStateOutput


class JointStateSource(IDeviceIOSource):
    """Stateless converter: DeviceIO ``JointStateOutput`` -> name-keyed joint-position group.

    Inputs:
        - "deviceio_joint_state": Raw ``JointStateOutput`` flatbuffer from ``JointStateTracker``.

    Outputs:
        - :data:`JOINTS`: optional positions in ``joint_names`` order (rad or m), absent
          when inactive. Missing joints map to zero; validity does not filter positions.
        - :data:`RAW` (only with ``include_raw=True``): slot 0 holds the original
          ``JointStateOutput`` or ``None`` when inactive. Use this for ``device_id`` and
          per-joint ``valid`` flags. Look up joints by name, not by position in this group.

    Usage::

        source = JointStateSource(name="leader", collection_id="so101_leader",
                                  joint_names=["shoulder_pan", ..., "gripper"])
        # In a TeleopSession the tracker is discovered from the pipeline and polled each frame.

    Note:
        ``joint_names`` defines the output group layout and must match the downstream consumer's
        expected order (e.g. ``JointStateRetargeterConfig.device_joints``).
    """

    JOINTS = "joints"
    RAW = "raw"

    def __init__(
        self,
        name: str,
        collection_id: str,
        joint_names: list[str],
        *,
        include_raw: bool = False,
    ) -> None:
        """Initialize the joint-state source node.

        Args:
            name: Unique name for this source node.
            collection_id: Tensor collection ID for the device (must match the plugin / pusher).
            joint_names: Ordered device DOF names; defines the static output spec and the order
                the downstream pipeline consumes.
            include_raw: Also expose the unfiltered sample from the same tracker poll.
        """
        import isaaccapture.deviceio as deviceio

        self._tracker = deviceio.JointStateTracker(collection_id)
        self._collection_id = collection_id
        self._joint_names = list(joint_names)
        self._include_raw = include_raw
        super().__init__(name)

    def get_tracker(self) -> "ITracker":
        """Return the ``JointStateTracker`` instance for ``TeleopSession`` to initialize."""
        return self._tracker

    def poll_tracker(self, deviceio_session: Any) -> RetargeterIO:
        """Poll the tracker and wrap the raw tracked data for the compute step."""
        tracked = self._tracker.get_data(deviceio_session)
        tg = TensorGroup(DeviceIOJointStateOutputTracked())
        tg[0] = tracked
        return {"deviceio_joint_state": tg}

    def input_spec(self) -> RetargeterIOType:
        """Declare the raw DeviceIO joint-state input."""
        return {"deviceio_joint_state": DeviceIOJointStateOutputTracked()}

    def output_spec(self) -> RetargeterIOType:
        """Declare the position group and, if requested, the original tracker sample."""
        spec: RetargeterIOType = {
            self.JOINTS: OptionalType(
                TensorGroupType(self.JOINTS, [FloatType(n) for n in self._joint_names])
            )
        }
        if self._include_raw:
            spec[self.RAW] = DeviceIOJointStateOutputTracked()
        return spec

    def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context) -> None:
        """Project positions by name without changing the original sample."""
        data: "JointStateOutput | None" = inputs["deviceio_joint_state"][0]
        if self._include_raw:
            outputs[self.RAW][0] = data

        out = outputs[self.JOINTS]
        if data is None:
            out.set_none()
            return

        by_name: dict[str, float] = {}
        for joint in data.joints:
            name = joint.name.decode() if isinstance(joint.name, bytes) else joint.name
            by_name[name] = float(joint.position)

        for i, name in enumerate(self._joint_names):
            out[i] = by_name.get(name, 0.0)
