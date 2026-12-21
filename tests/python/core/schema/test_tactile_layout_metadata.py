# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tactile layout snapshots, mesh binding invariants, and nested view lifetime."""

import gc

import numpy as np
import pytest

from isaaccapture.schema import (
    BarycentricBinding,
    MeshRef,
    MeshTactileLayout,
    MeshTaxel,
    RectangleFootprint,
    SomaHandSide,
    SomaLod,
    SomaMesh,
    TactileLayoutMetadata,
    TaxelFootprint,
)


def binding(**overrides):
    values = {
        "triangle_index": 42,
        "barycentric_uv": (0.25, 0.5),
        "tangent_coefficients": (0.6, 0.8),
    }
    return BarycentricBinding(**(values | overrides))


def taxel(**overrides):
    footprint = overrides.pop("footprint", RectangleFootprint(0.004, 0.002))
    return MeshTaxel(binding(**overrides), footprint)


def soma_asset(**overrides):
    fields = {
        "version": "v0.3.1",
        "lod": SomaLod.MID,
        "hand_side": SomaHandSide.RIGHT,
        "geometry_sha256": bytes(range(32)),
    }
    return SomaMesh(**(fields | overrides))


@pytest.mark.parametrize("side", [SomaHandSide.LEFT, SomaHandSide.RIGHT])
@pytest.mark.parametrize("lod", [SomaLod.MID, SomaLod.LOW, SomaLod.XLO])
def test_mesh_metadata_round_trip(side, lod):
    value = TactileLayoutMetadata(
        mesh=MeshTactileLayout(
            asset=soma_asset(hand_side=side, lod=lod),
            taxels=[
                taxel(),
                MeshTaxel(
                    BarycentricBinding(7, (0.0, 1.0), (-1.0, 0.0)),
                    RectangleFootprint(0.006, 0.003),
                ),
            ],
        )
    )
    encoded = value.to_bytes()
    assert encoded[4:8] == b"TLAY"
    decoded = TactileLayoutMetadata.from_bytes(encoded)
    assert decoded.to_bytes() == encoded
    assert decoded.taxel_count == 2
    layout = decoded.mesh
    asset = layout.asset
    assert layout.asset_type == MeshRef.SomaMesh
    assert isinstance(asset, SomaMesh)
    assert asset.version == "v0.3.1"
    assert asset.lod == lod
    assert asset.hand_side == side
    assert asset.geometry_sha256 == bytes(range(32))
    first, second = layout.taxels
    assert first.footprint_type == TaxelFootprint.RectangleFootprint
    anchor = first.binding
    rectangle = first.footprint
    del decoded, layout, asset, first
    gc.collect()
    assert anchor.triangle_index == 42
    assert anchor.barycentric_uv == (0.25, 0.5)
    assert anchor.tangent_coefficients == pytest.approx((0.6, 0.8))
    assert rectangle.width_m == pytest.approx(0.004)
    assert second.binding.triangle_index == 7
    assert second.binding.barycentric_uv == (0.0, 1.0)
    assert second.binding.tangent_coefficients == (-1.0, 0.0)
    assert second.footprint.height_m == pytest.approx(0.003)


def test_layout_snapshot_requires_supported_root():
    mesh = MeshTactileLayout(soma_asset(), [taxel()])
    encoded = TactileLayoutMetadata(mesh).to_bytes()
    for bad in (mesh.to_bytes(), encoded[:4] + b"WRNG" + encoded[8:]):
        with pytest.raises(
            ValueError, match="invalid TactileLayoutMetadata FlatBuffer"
        ):
            TactileLayoutMetadata.from_bytes(bad)


@pytest.mark.parametrize(
    "field, value",
    [
        ("version", ""),
        ("lod", SomaLod.UNSPECIFIED),
        ("hand_side", SomaHandSide.UNSPECIFIED),
        ("geometry_sha256", b"x" * 31),
        ("geometry_sha256", b"x" * 33),
    ],
)
def test_invalid_soma_mesh(field, value):
    with pytest.raises(ValueError, match=field):
        soma_asset(**{field: value})


@pytest.mark.parametrize("index", [0, np.uint32(42), 2**32 - 1])
def test_triangle_index_preserves_uint32(index):
    mesh = MeshTactileLayout(soma_asset(), [taxel(triangle_index=index)])
    encoded = TactileLayoutMetadata(mesh).to_bytes()
    anchor = TactileLayoutMetadata.from_bytes(encoded).mesh.taxels[0].binding
    gc.collect()
    assert anchor.triangle_index == index


@pytest.mark.parametrize("index", [-1, 2**32])
def test_triangle_index_out_of_range(index):
    with pytest.raises(ValueError, match="triangle_index"):
        binding(triangle_index=index)


@pytest.mark.parametrize("index", [1.5, np.float32(1.5)])
def test_triangle_index_is_not_truncated(index):
    with pytest.raises(TypeError, match="triangle_index"):
        binding(triangle_index=index)


@pytest.mark.parametrize("field", ["barycentric_uv", "tangent_coefficients"])
@pytest.mark.parametrize("values", [(1.0,), (1.0, 0.0, 0.0)])
def test_binding_requires_pairs(field, values):
    with pytest.raises(TypeError, match=field):
        binding(**{field: values})


def test_mesh_taxel_requires_binding_and_footprint():
    with pytest.raises(TypeError, match="footprint"):
        MeshTaxel(binding=binding())
    with pytest.raises(TypeError, match="binding"):
        MeshTaxel(footprint=RectangleFootprint(0.004, 0.002))


def test_mesh_layout_requires_taxels():
    with pytest.raises(ValueError, match="taxels"):
        MeshTactileLayout(soma_asset(), [])


@pytest.mark.parametrize(
    "field, value",
    [
        ("barycentric_uv", (0.7, 0.6)),
        ("barycentric_uv", (np.nan, 0.6)),
        ("barycentric_uv", (-0.1, 0.5)),
        ("tangent_coefficients", (2.0, 0.0)),
        ("tangent_coefficients", (1.0, np.inf)),
        ("footprint", RectangleFootprint(0.0, 1.0)),
        ("footprint", RectangleFootprint(1.0, np.nan)),
    ],
)
def test_mesh_layout_rejects_bad_rows(field, value):
    path = "footprint" if field == "footprint" else rf"binding\.{field}"
    with pytest.raises(ValueError, match=rf"taxels\[1\]\.{path}"):
        MeshTactileLayout(soma_asset(), [taxel(), taxel(**{field: value})])
