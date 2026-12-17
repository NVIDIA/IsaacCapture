# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the TactileSource DeviceIO converter.

Payloads use real schema bindings; polling uses a mock tracker.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest

from isaaccapture.retargeting_engine.deviceio_source_nodes import (
    DeviceIOTactileIndex,
    TactileSource,
)
from isaaccapture.retargeting_engine.tensor_types import TactileLBSLayoutIndex
from isaaccapture.retargeting_engine.interface.base_retargeter import _make_output_group
from isaaccapture.retargeting_engine.interface.tensor_group import TensorGroup
from isaaccapture.schema import (
    HandJoint,
    HandSkeletonRef,
    LBS,
    MeshAssetRef,
    MeshBarycentric,
    MeshTactileLayout,
    RectangleFootprint,
    TactileDataArray,
    TactileLayoutEntry,
    TactileLayoutMetadata,
    TactileMetadata,
)

NUM_SEGMENTS = 2
NUM_TAXELS = 3


def _source(**kwargs) -> TactileSource:
    args = dict(
        collection_id="tactile/right", num_segments=NUM_SEGMENTS, num_taxels=NUM_TAXELS
    )
    args.update(kwargs)
    return TactileSource("tactile", **args)


def _inputs(source, data, metadata) -> dict:
    tg = TensorGroup(source.input_spec()["deviceio_tactile"])
    tg[DeviceIOTactileIndex.TRACKED] = data
    tg[DeviceIOTactileIndex.METADATA] = metadata
    return {"deviceio_tactile": tg}


def _outputs(source) -> dict:
    return {name: _make_output_group(gt) for name, gt in source.output_spec().items()}


def _metadata(
    num_segments: int = NUM_SEGMENTS,
    num_taxels: int = NUM_TAXELS,
    *,
    taxel_x: float = 0.01,
) -> TactileMetadata:
    indices = np.zeros((num_taxels, 4), np.uint32)
    weights = np.zeros((num_taxels, 4), np.float32)
    weights[:, 0] = 1.0
    segment_poses = np.zeros((num_segments, 7), np.float32)
    segment_poses[:, 6] = 1
    taxel_poses = np.zeros((num_taxels, 7), np.float32)
    taxel_poses[:, :3] = (taxel_x, 0.01, 0.01)
    taxel_poses[:, 6] = 1
    return TactileMetadata(
        LBS(segment_poses, taxel_poses, indices, weights),
        HandSkeletonRef([HandJoint(i) for i in range(num_segments)]),
    )


class TestTactileSource:
    def test_creation_and_tracker(self):
        assert _source().get_tracker().get_name() == "TactileTracker"

    def test_poll_reads_data_and_metadata_from_one_tracker(self):
        src = _source()
        data = TactileDataArray(np.zeros((NUM_TAXELS, 3), np.float32))
        metadata = _metadata()
        tracker = MagicMock()
        tracker.get_data.return_value = data
        tracker.get_metadata.return_value = metadata
        src._tracker = tracker
        session = object()

        inputs = src.poll_tracker(session)

        tracker.get_data.assert_called_once_with(session)
        tracker.get_metadata.assert_called_once_with(session)
        assert inputs["deviceio_tactile"][DeviceIOTactileIndex.TRACKED] is data
        assert inputs["deviceio_tactile"][DeviceIOTactileIndex.METADATA] is metadata

    def test_specs(self):
        src = _source()
        assert list(src.input_spec()) == ["deviceio_tactile"]
        forces = src.output_spec()[TactileSource.FORCES]
        assert forces.is_optional
        assert forces.inner_type.types[0].shape == (NUM_TAXELS, 3)
        assert src.output_spec()[TactileSource.LAYOUT].is_optional

    def test_active_conversion(self):
        src = _source()
        forces = np.arange(9, dtype=np.float32).reshape(3, 3)
        outputs = _outputs(src)
        src.compute(_inputs(src, TactileDataArray(forces), _metadata()), outputs)

        np.testing.assert_array_equal(
            np.asarray(outputs[TactileSource.FORCES][0]), forces
        )
        group = outputs[TactileSource.LAYOUT]
        assert not group.is_none
        joints = np.asarray(group[TactileLBSLayoutIndex.SEGMENT_JOINT_IDS])
        assert joints.dtype == np.int32
        assert joints.tolist() == [0, 1]
        assert (
            np.asarray(group[TactileLBSLayoutIndex.TAXEL_SEGMENT_INDICES]).dtype
            == np.int32
        )
        np.testing.assert_array_equal(
            np.asarray(group[TactileLBSLayoutIndex.TAXEL_BIND_POSES])[:, 3:],
            np.tile([0.0, 0.0, 0.0, 1.0], (NUM_TAXELS, 1)),
        )

    def test_layout_outputs_do_not_alias_the_metadata(self):
        src = _source()
        metadata = _metadata()
        encoded = metadata.to_bytes()
        outputs = _outputs(src)
        src.compute(_inputs(src, None, metadata), outputs)

        group = outputs[TactileSource.LAYOUT]
        for index in TactileLBSLayoutIndex:
            array = np.asarray(group[index])
            array[...] = 7
        assert metadata.to_bytes() == encoded

    def test_layout_tracker_snapshot_and_forces(self):
        src = _source(layout_metadata=True)
        assert src.get_tracker().get_name() == "TactileLayoutTracker"
        layout = MeshTactileLayout(
            MeshAssetRef(bytes(32), b"x" * 32),
            MeshBarycentric(
                np.arange(NUM_TAXELS),
                np.zeros((NUM_TAXELS, 2)),
                np.tile([1.0, 0.0], (NUM_TAXELS, 1)),
                [RectangleFootprint(0.003, 0.002)] * NUM_TAXELS,
            ),
        )
        metadata = TactileLayoutMetadata(
            [TactileLayoutEntry("soma", layout), TactileLayoutEntry("scan", layout)]
        )
        forces = np.arange(9, dtype=np.float32).reshape(3, 3)
        src._tracker = MagicMock()
        src._tracker.get_data.return_value = TactileDataArray(forces)
        src._tracker.get_metadata.return_value = metadata
        inputs = src.poll_tracker(object())
        assert inputs["deviceio_tactile"][DeviceIOTactileIndex.METADATA] is metadata
        outputs = src(inputs)
        assert outputs[TactileSource.LAYOUT].is_none
        np.testing.assert_array_equal(outputs[TactileSource.FORCES][0], forces)

        wrong_count = _source(layout_metadata=True, num_taxels=NUM_TAXELS + 1)
        with pytest.raises(ValueError, match="metadata has 3 taxels"):
            wrong_count(_inputs(wrong_count, None, metadata))

    def test_metadata_without_data(self):
        src = _source()
        outputs = _outputs(src)
        src.compute(_inputs(src, None, _metadata()), outputs)
        assert outputs[TactileSource.FORCES].is_none
        assert not outputs[TactileSource.LAYOUT].is_none

    def test_inactive_sets_none(self):
        src = _source()
        outputs = _outputs(src)
        src.compute(_inputs(src, None, None), outputs)
        assert outputs[TactileSource.FORCES].is_none
        assert outputs[TactileSource.LAYOUT].is_none

    def test_taxel_count_mismatch_raises(self):
        src = _source(num_taxels=4)
        frame = TactileDataArray(np.zeros((3, 3), np.float32))
        with pytest.raises(ValueError, match="3 taxels"):
            src.compute(_inputs(src, frame, None), _outputs(src))

    def test_metadata_count_mismatch_raises(self):
        src = _source(num_segments=NUM_SEGMENTS + 1)
        with pytest.raises(ValueError, match="2 segments"):
            src.compute(_inputs(src, None, _metadata()), _outputs(src))

    def test_layout_arrays_are_reused_while_forces_update(self):
        src = _source()
        metadata = _metadata()
        first = src(
            _inputs(
                src, TactileDataArray(np.zeros((NUM_TAXELS, 3), np.float32)), metadata
            )
        )
        second = src(
            _inputs(
                src, TactileDataArray(np.ones((NUM_TAXELS, 3), np.float32)), metadata
            )
        )

        assert first[TactileSource.LAYOUT] is not second[TactileSource.LAYOUT]
        for index in TactileLBSLayoutIndex:
            array = first[TactileSource.LAYOUT][index]
            assert second[TactileSource.LAYOUT][index] is array
            np.testing.assert_array_equal(np.from_dlpack(array), array)
        np.testing.assert_array_equal(first[TactileSource.FORCES][0], 0)
        np.testing.assert_array_equal(second[TactileSource.FORCES][0], 1)

    def test_layout_cache_follows_the_metadata_buffer(self):
        src = _source()
        metadata = _metadata()
        first = src(_inputs(src, None, metadata))
        replacement = _metadata(taxel_x=0.02)
        second = src(_inputs(src, None, replacement))

        for index in TactileLBSLayoutIndex:
            assert (
                second[TactileSource.LAYOUT][index]
                is not first[TactileSource.LAYOUT][index]
            )
        taxel_poses = TactileLBSLayoutIndex.TAXEL_BIND_POSES
        np.testing.assert_array_equal(
            first[TactileSource.LAYOUT][taxel_poses][:, 0], np.float32(0.01)
        )
        np.testing.assert_array_equal(
            second[TactileSource.LAYOUT][taxel_poses][:, 0], np.float32(0.02)
        )

        with pytest.raises(ValueError, match="4 taxels"):
            src(_inputs(src, None, _metadata(num_taxels=NUM_TAXELS + 1)))

        outputs = _outputs(src)
        src.compute(_inputs(src, None, None), outputs)
        assert outputs[TactileSource.LAYOUT].is_none
        src.compute(_inputs(src, None, replacement), outputs)
        for index in TactileLBSLayoutIndex:
            assert (
                outputs[TactileSource.LAYOUT][index]
                is second[TactileSource.LAYOUT][index]
            )
