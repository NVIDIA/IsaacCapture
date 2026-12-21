# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tactile Source Node - DeviceIO to Retargeting Engine converter.

``TactileSource`` turns per-frame ``TactileDataArray`` into a force array, and the tracker's
metadata into the arrays that lay those forces out. Taxel and joint counts are fixed at
construction so the retargeting graph has a static spec.
"""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

import numpy as np

from isaaccapture.schema import TactileLayoutMetadata

from .interface import IDeviceIOSource
from ..interface.retargeter_core_types import RetargeterIO, RetargeterIOType
from ..interface.tensor_group import TensorGroup
from ..interface.tensor_group_type import OptionalType
from ..tensor_types import (
    TactileForces,
    TactileLBSLayout,
    TactileLBSLayoutIndex,
)
from .deviceio_tensor_types import DeviceIOTactileIndex, DeviceIOTactileTracked

if TYPE_CHECKING:
    from isaaccapture.deviceio_trackers import ITracker
    from isaaccapture.schema import TactileDataArray, TactileMetadata


class TactileSource(IDeviceIOSource):
    """Convert tactile frames and metadata into per-taxel forces and an LBS layout.

    Outputs (Optional):
        - :data:`FORCES`: :func:`TactileForces` of ``num_taxels``, in ``TactileMetadata`` taxel
          order; absent when the device is inactive.
        - :data:`LAYOUT`: :func:`TactileLBSLayout` of ``num_segments`` x ``num_taxels``; absent
          unless the tracker holds an LBS layout. Mesh bindings expose only the force output.

    A frame or metadata whose counts differ from the constructor's raises ``ValueError``.
    Layout arrays are reused across frames; copy them before modifying them.
    """

    FORCES = "taxel_forces"
    LAYOUT = "tactile_layout"

    def __init__(
        self,
        name: str,
        collection_id: str,
        num_segments: int,
        num_taxels: int,
        max_flatbuffer_size: Optional[int] = None,
        *,
        layout_metadata: bool = False,
    ) -> None:
        """Initialize the tactile source.

        Args:
            name: Unique name for this source node.
            collection_id: Tensor collection ID of the producer's ``TactileDataArray`` stream.
            num_segments: Referenced joint count; fixes the LBS layout output spec.
            num_taxels: Taxel count of the device; fixes the output specs.
            max_flatbuffer_size: Override for ``TactileTracker``'s default collection size.
            layout_metadata: Read the layout snapshot with ``TactileLayoutTracker``.
        """
        if layout_metadata:
            from isaaccapture.deviceio_trackers import (
                TactileLayoutTracker as tracker_type,
            )
        else:
            from isaaccapture.deviceio_trackers import TactileTracker as tracker_type

        self._tracker = (
            tracker_type(collection_id)
            if max_flatbuffer_size is None
            else tracker_type(collection_id, max_flatbuffer_size)
        )
        self._layout_metadata = layout_metadata
        self._num_segments = int(num_segments)
        self._num_taxels = int(num_taxels)
        self._layout_cache: (
            tuple[dict[TactileLBSLayoutIndex, np.ndarray], np.ndarray] | None
        ) = None
        super().__init__(name)

    def get_tracker(self) -> "ITracker":
        """Return the tactile tracker for ``TeleopSession`` to initialize."""
        return self._tracker

    def poll_tracker(self, deviceio_session: Any) -> RetargeterIO:
        """Poll the tracker's frame and metadata for the compute step."""
        tg = TensorGroup(DeviceIOTactileTracked(layout_metadata=self._layout_metadata))
        tg[DeviceIOTactileIndex.TRACKED] = self._tracker.get_data(deviceio_session)
        tg[DeviceIOTactileIndex.METADATA] = self._tracker.get_metadata(deviceio_session)
        return {"deviceio_tactile": tg}

    def input_spec(self) -> RetargeterIOType:
        """Declare the raw DeviceIO tactile input."""
        return {
            "deviceio_tactile": DeviceIOTactileTracked(
                layout_metadata=self._layout_metadata
            )
        }

    def output_spec(self) -> RetargeterIOType:
        """Declare the force and LBS layout outputs (Optional -- may be absent)."""
        return {
            self.FORCES: OptionalType(TactileForces(self._num_taxels)),
            self.LAYOUT: OptionalType(
                TactileLBSLayout(self._num_segments, self._num_taxels)
            ),
        }

    def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context) -> None:
        """Publish forces and a cached LBS layout; mark absent outputs with ``set_none()``."""
        data: "TactileDataArray | None" = inputs["deviceio_tactile"][
            DeviceIOTactileIndex.TRACKED
        ]
        metadata: "TactileMetadata | TactileLayoutMetadata | None" = inputs[
            "deviceio_tactile"
        ][DeviceIOTactileIndex.METADATA]

        forces_out = outputs[self.FORCES]
        if data is None:
            forces_out.set_none()
        else:
            forces = data.taxel_forces
            if len(forces) != self._num_taxels:
                raise ValueError(
                    f"{self.name}: frame has {len(forces)} taxels, source expects {self._num_taxels}"
                )
            forces_out[0] = forces

        layout_out = outputs[self.LAYOUT]
        if metadata is None or isinstance(metadata, TactileLayoutMetadata):
            if metadata is not None and metadata.taxel_count != self._num_taxels:
                raise ValueError(
                    f"{self.name}: metadata has {metadata.taxel_count} taxels, "
                    f"source expects {self._num_taxels}"
                )
            layout_out.set_none()
            return
        geometry_mapping = metadata.geometry_mapping
        segment_source = metadata.segment_source
        if geometry_mapping is None or segment_source is None:
            raise ValueError(
                f"{self.name}: metadata must specify geometry_mapping and segment_source"
            )
        # Normalize the schema stub's array type without copying its storage.
        segment_bind_poses = np.asarray(geometry_mapping.segment_bind_poses)
        if self._layout_cache is None or not np.shares_memory(
            segment_bind_poses, self._layout_cache[1]
        ):
            num_segments, num_taxels = (
                len(segment_source.joint_ids),
                len(geometry_mapping.taxel_bind_poses),
            )
            if (num_segments, num_taxels) != (self._num_segments, self._num_taxels):
                raise ValueError(
                    f"{self.name}: metadata has {num_segments} segments and {num_taxels} taxels, "
                    f"source expects {self._num_segments} and {self._num_taxels}"
                )
            values = {
                TactileLBSLayoutIndex.SEGMENT_JOINT_IDS: np.asarray(
                    segment_source.joint_ids, dtype=np.int32
                ),
                TactileLBSLayoutIndex.SEGMENT_BIND_POSES: segment_bind_poses,
                TactileLBSLayoutIndex.TAXEL_BIND_POSES: geometry_mapping.taxel_bind_poses,
                TactileLBSLayoutIndex.TAXEL_SEGMENT_INDICES: geometry_mapping.taxel_segment_indices,
                TactileLBSLayoutIndex.TAXEL_SEGMENT_WEIGHTS: geometry_mapping.taxel_segment_weights,
            }
            arrays = {}
            for index, value in values.items():
                # Copy once: graph consumers must not alter the tracker's metadata baseline.
                array = np.asarray(value)
                arrays[index] = array.astype(
                    np.int32 if array.dtype == np.uint32 else array.dtype
                )
            # Views keep the buffer alive and identify it across fresh Python wrappers.
            self._layout_cache = (arrays, segment_bind_poses)
        layout, _ = self._layout_cache
        for index, array in layout.items():
            layout_out[index] = array
