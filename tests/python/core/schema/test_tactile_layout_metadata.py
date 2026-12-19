# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tactile layout snapshots, mesh binding invariants, and nested view lifetime."""

import gc

import numpy as np
import pytest

from isaaccapture.schema import (
    MeshAssetRef,
    MeshBarycentric,
    MeshTactileLayout,
    RectangleFootprint,
    TactileLayoutEntry,
    TactileLayoutMetadata,
)


def mesh_layout(**overrides):
    values = {
        "triangle_indices": np.array([42, 7], dtype=np.uint32),
        "barycentric_uv": [[0.25, 0.5], [0.0, 1.0]],
        "tangent_coefficients": [[0.6, 0.8], [-1.0, 0.0]],
        "footprints": [
            RectangleFootprint(0.004, 0.002),
            RectangleFootprint(0.006, 0.003),
        ],
    }
    return MeshBarycentric(**(values | overrides))


@pytest.mark.parametrize("uri", [None, "file:///assets/right.json"])
def test_mesh_metadata_round_trip(uri):
    manifest, topology = bytes(range(32)), bytes(reversed(range(32)))
    value = TactileLayoutMetadata(
        [mesh_entry("soma", asset=MeshAssetRef(manifest, topology, uri))]
    )
    decoded = TactileLayoutMetadata.from_bytes(value.to_bytes())
    assert decoded.to_bytes() == value.to_bytes()
    assert decoded.taxel_count == 2
    layout = decoded.get_layout("soma").layout
    asset = layout.asset
    binding = layout.binding
    assert asset.model_manifest_sha256 == manifest
    assert asset.topology_sha256 == topology
    assert asset.model_manifest_uri == uri
    tangents = binding.tangent_coefficients
    footprints = binding.footprints
    assert binding.triangle_indices.dtype == np.uint32
    np.testing.assert_array_equal(binding.triangle_indices, [42, 7])
    np.testing.assert_array_equal(binding.barycentric_uv, [[0.25, 0.5], [0.0, 1.0]])
    del decoded, layout, binding
    gc.collect()
    assert not tangents.flags.writeable
    np.testing.assert_allclose(tangents, [[0.6, 0.8], [-1.0, 0.0]])
    assert footprints[0].width_m == pytest.approx(0.004)
    assert footprints[1].height_m == pytest.approx(0.003)


def mesh_entry(layout_id, *, asset=None, **overrides):
    if asset is None:
        asset = MeshAssetRef(bytes(32), b"x" * 32)
    return TactileLayoutEntry(
        layout_id, MeshTactileLayout(asset, mesh_layout(**overrides))
    )


def test_layout_snapshot_round_trip_keeps_alternative_and_taxel_order():
    metadata = TactileLayoutMetadata(
        [mesh_entry("soma"), mesh_entry("scan", triangle_indices=np.array([8, 9]))]
    )
    encoded = metadata.to_bytes()
    assert encoded[4:8] == b"TLAY"
    decoded = TactileLayoutMetadata.from_bytes(encoded)
    assert decoded.to_bytes() == encoded
    assert decoded.taxel_count == 2
    assert [entry.layout_id for entry in decoded.layouts] == ["soma", "scan"]
    np.testing.assert_array_equal(
        decoded.get_layout("soma").layout.binding.triangle_indices, [42, 7]
    )
    scan_binding = decoded.get_layout("scan").layout.binding
    del decoded, metadata
    np.testing.assert_array_equal(scan_binding.triangle_indices, [8, 9])


def test_layout_snapshot_requires_supported_root_and_known_layout_id():
    modern = TactileLayoutMetadata([mesh_entry("soma")])
    wrong_root = modern.get_layout("soma").to_bytes()
    with pytest.raises(KeyError, match="unknown"):
        modern.get_layout("unknown")
    encoded = modern.to_bytes()
    for bad in (wrong_root, encoded[:4] + b"WRNG" + encoded[8:]):
        with pytest.raises(
            ValueError, match="invalid TactileLayoutMetadata FlatBuffer"
        ):
            TactileLayoutMetadata.from_bytes(bad)


def test_layout_snapshot_rejects_empty_duplicate_and_mismatched_layouts():
    with pytest.raises(ValueError, match="at least one layout"):
        TactileLayoutMetadata([])
    with pytest.raises(ValueError, match="nonempty layout ID"):
        mesh_entry("")
    entry = mesh_entry("soma")
    with pytest.raises(ValueError, match="unique layout IDs"):
        TactileLayoutMetadata([entry, entry])
    alternate = mesh_entry(
        "scan",
        triangle_indices=np.array([1]),
        barycentric_uv=[[0, 0]],
        tangent_coefficients=[[1, 0]],
        footprints=[RectangleFootprint(0.004, 0.002)],
    )
    with pytest.raises(ValueError, match="same taxel count"):
        TactileLayoutMetadata([entry, alternate])
    with pytest.raises(ValueError, match="finite unit coefficient pair"):
        TactileLayoutMetadata(
            [entry, mesh_entry("scan", tangent_coefficients=[[0, 0], [1, 0]])]
        )


@pytest.mark.parametrize(
    "manifest, topology", [(b"x" * 31, b"y" * 32), (b"x" * 32, b"y" * 33)]
)
def test_mesh_metadata_requires_both_digests(manifest, topology):
    with pytest.raises(ValueError, match="32 raw SHA-256 bytes"):
        MeshAssetRef(manifest, topology)


@pytest.mark.parametrize(
    "indices", [np.array([-1, 2]), np.array([2**32, 2]), np.array([1.5, 2])]
)
def test_mesh_triangle_indices_are_not_truncated(indices):
    with pytest.raises(ValueError, match="triangle_indices"):
        mesh_layout(triangle_indices=indices)


@pytest.mark.parametrize(
    "overrides, field",
    [
        (dict(barycentric_uv=[[0.7, 0.6], [0.0, 1.0]]), "barycentric_uv"),
        (dict(barycentric_uv=[[np.nan, 0.6], [0.0, 1.0]]), "barycentric_uv"),
        (dict(tangent_coefficients=[[2.0, 0.0], [1.0, 0.0]]), "tangent_coefficients"),
        (dict(footprints=[]), "footprints"),
        (
            dict(footprints=[RectangleFootprint(0, 1), RectangleFootprint(1, 1)]),
            "footprints",
        ),
    ],
)
def test_mesh_metadata_rejects_bad_rows(overrides, field):
    with pytest.raises(ValueError, match=field):
        TactileLayoutMetadata([mesh_entry("soma", **overrides)])
