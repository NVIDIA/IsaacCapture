# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A source node for a generic SE3 tracker: one rigid-body pose per collection."""

from typing import Any

import numpy as np

from isaaccapture.deviceio_trackers import Se3Tracker
from isaaccapture.retargeting_engine.deviceio_source_nodes import IDeviceIOSource
from isaaccapture.retargeting_engine.interface.retargeter_core_types import (
    RetargeterIO,
    RetargeterIOType,
)
from isaaccapture.retargeting_engine.interface.tensor_group import TensorGroup
from isaaccapture.retargeting_engine.interface.tensor_group_type import (
    OptionalType,
    TensorGroupType,
)
from isaaccapture.retargeting_engine.interface.tensor_type import TensorType
from isaaccapture.retargeting_engine.tensor_types import DLDataType, NDArrayType
from isaaccapture.schema import Se3TrackerPose


class _Se3TrackerPoseTracked(TensorType):
    """Carries the tracker's ``Se3TrackerPose``, or None before the first sample."""

    def _check_instance_compatibility(self, other: TensorType) -> bool:
        return True

    def validate_value(self, value: Any) -> None:
        if value is not None and not isinstance(value, Se3TrackerPose):
            raise TypeError(
                f"Expected Se3TrackerPose for '{self.name}', got {type(value).__name__}"
            )


def _tracked_type() -> TensorGroupType:
    return TensorGroupType(
        "deviceio_se3_tracker_pose", [_Se3TrackerPoseTracked("se3_tracked")]
    )


class Se3TrackerSource(IDeviceIOSource):
    """``Se3TrackerPose`` to ``se3_pose``: float32 ``[x, y, z, qx, qy, qz, qw]``.

    The output is absent before the first sample and while tracking is lost. The
    pose is in the producer's frame. ``name`` is the MCAP channel base name; a
    replay finds its data by it and ignores ``collection_id``.
    """

    OUTPUT = "se3_pose"

    def __init__(self, name: str, collection_id: str) -> None:
        self._tracker = Se3Tracker(collection_id)
        super().__init__(name)

    def get_tracker(self) -> Se3Tracker:
        return self._tracker

    def poll_tracker(self, deviceio_session: Any) -> RetargeterIO:
        group = TensorGroup(_tracked_type())
        group[0] = self._tracker.get_data(deviceio_session)
        return {"deviceio_se3": group}

    def input_spec(self) -> RetargeterIOType:
        return {"deviceio_se3": _tracked_type()}

    def output_spec(self) -> RetargeterIOType:
        pose = NDArrayType("pose", shape=(7,), dtype=DLDataType.FLOAT, dtype_bits=32)
        return {self.OUTPUT: OptionalType(TensorGroupType(self.OUTPUT, [pose]))}

    def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context) -> None:
        tracked: Se3TrackerPose | None = inputs["deviceio_se3"][0]
        output = outputs[self.OUTPUT]
        if tracked is None or not tracked.is_valid:
            output.set_none()
            return
        position, orientation = tracked.pose.position, tracked.pose.orientation
        output[0] = np.array(
            [
                position.x,
                position.y,
                position.z,
                orientation.x,
                orientation.y,
                orientation.z,
                orientation.w,
            ],
            dtype=np.float32,
        )
