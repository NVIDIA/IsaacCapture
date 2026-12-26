# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import pytest

from isaaccapture import schema as s
from isaaccapture.tactile import (
    MeshAssetResolver,
    mesh_binding as mb,
    soma_hand_asset_ref,
)

TRI = np.array([[0, 0, 0], [2, 0, 0], [1, 1, 0]]) * 0.001


def test_skew_face_axes_force_and_rectangle():
    tangent = mb.encode_tangent(TRI, [0, 1, 2])
    np.testing.assert_allclose(tangent, np.array([-1, 2]) / np.sqrt(5))
    frames = mb.reconstruct(TRI, [[0, 1, 2]], [0], [[0.25, 0.25]], [tangent])
    np.testing.assert_allclose(frames.centers_m, [[0.00075, 0.00025, 0]])
    np.testing.assert_allclose(mb.rotate_forces(frames, [[1, 2, 3]]), [[-2, 1, 3]])
    corners = mb.place_footprints(frames, [[0.004, 0.002]])
    np.testing.assert_allclose(
        corners[0] - frames.centers_m[0],
        np.array([[1, -2, 0], [1, 2, 0], [-1, 2, 0], [-1, -2, 0]]) * 0.001,
        atol=1e-12,
    )
    with pytest.raises(ValueError):
        mb.encode_tangent(TRI, [0, 0, 1])


@pytest.mark.parametrize("bad", [0, np.nan, np.inf])
def test_invalid_pose_only_masks_rows_on_affected_face(bad):
    rect = s.RectangleFootprint(0.004, 0.002)
    taxels = [
        s.MeshTaxel(s.BarycentricBinding(i, (0.25, 0.25), (1, 0)), rect)
        for i in (1, 0, 1)
    ]
    bindings = mb.prepare_bindings(
        s.MeshTactileLayout(soma_hand_asset_ref("right"), taxels)
    )
    assert all(not a.flags.writeable for a in bindings)
    np.testing.assert_array_equal(bindings.rows, [1, 0, 1])
    vertices = np.vstack((TRI, [bad, 0, 0]))
    frames = mb.reconstruct(
        vertices, [[0, 1, 2], [0, 3, 2]], bindings.rows, bindings.uv, bindings.tangents
    )
    np.testing.assert_array_equal(frames.valid, [False, True, False])
    for value in (
        frames.centers_m,
        frames.basis,
        mb.rotate_forces(frames, np.ones((3, 3))),
        mb.place_footprints(frames, bindings.sizes_m),
    ):
        assert np.isnan(value[[0, 2]]).all() and np.isfinite(value[1]).all()


def test_short_edge_is_rejected_at_every_corner():
    tri = TRI.copy()
    tri[2] = (0, 1e-9, 0)
    assert not mb.valid_triangles([np.roll(tri, i, axis=0) for i in range(3)]).any()


def test_inputs_are_checked_before_indexing_or_broadcasting():
    args = dict(V=TRI, F=[[0, 1, 2]], rows=[0], uv=[[0, 1]], tangents=[[1, 0]])
    for field, value in [
        ("rows", [-1]),
        ("rows", [1]),
        ("rows", [0.1]),
        ("F", [[0, 1, -1]]),
        ("F", [[0, 1, 3]]),
        ("uv", [[1, 1]]),
        ("uv", [[np.nan, 0]]),
        ("tangents", [[1, 1]]),
    ]:
        with pytest.raises(ValueError):
            mb.reconstruct(**(args | {field: value}))
    frames = mb.reconstruct(**args)
    for forces in ([1, 2, 3], [[1, 2, np.inf]]):
        with pytest.raises(ValueError):
            mb.rotate_forces(frames, forces)
    with pytest.raises(ValueError):
        mb.place_footprints(frames, [[1, 0]])


@pytest.mark.parametrize(
    "side,lod,palm,back,sign",
    [
        ("left", s.SomaLod.MID, 591, 541, 1),
        ("right", s.SomaLod.MID, 590, 536, -1),
        ("left", s.SomaLod.LOW, 146, 135, 1),
        ("right", s.SomaLod.LOW, 147, 134, -1),
        ("left", s.SomaLod.XLO, 129, 120, 1),
        ("right", s.SomaLod.XLO, 130, 120, -1),
    ],
)
def test_outward_winding(side, lod, palm, back, sign):
    root = os.getenv("SOMA_ASSETS")
    if not root:
        pytest.skip("Set SOMA_ASSETS for the v0.3.1 reference hands")
    model = MeshAssetResolver(root).resolve(soma_hand_asset_ref(side, lod=lod))
    # Opposing surfaces near the middle metacarpal, identified by position in the T-pose.
    frames = mb.reconstruct(
        model.reference_vertices_m,
        model.faces,
        [palm, back],
        [[1 / 3, 1 / 3]] * 2,
        [[1, 0]] * 2,
    )
    expected = np.array([sign, -sign])
    assert (frames.centers_m[:, 2] * expected > 0.01).all()
    assert (frames.basis[:, 2, 2] * expected > 0.8).all()
