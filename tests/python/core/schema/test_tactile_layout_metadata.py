# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tactile layout snapshots, mesh binding invariants, and nested view lifetime."""

import gc

import numpy as np
import pytest

from isaaccapture import schema as s


def binding(**overrides):
    values = {
        "triangle_index": 42,
        "barycentric_uv": (0.25, 0.5),
        "tangent_coefficients": (0.6, 0.8),
    }
    return s.BarycentricBinding(**(values | overrides))


def taxel(**overrides):
    footprint = overrides.pop("footprint", s.RectangleFootprint(0.004, 0.002))
    return s.MeshTaxel(binding(**overrides), footprint)


def soma_asset(**overrides):
    fields = {
        "version": "v0.3.1",
        "lod": s.SomaLod.MID,
        "hand_side": s.SomaHandSide.RIGHT,
        "geometry_sha256": bytes(range(32)),
    }
    return s.SomaMesh(**(fields | overrides))


@pytest.mark.parametrize("side", [s.SomaHandSide.LEFT, s.SomaHandSide.RIGHT])
@pytest.mark.parametrize("lod", [s.SomaLod.MID, s.SomaLod.LOW, s.SomaLod.XLO])
def test_mesh_metadata_round_trip(side, lod):
    asset = soma_asset(hand_side=side, lod=lod)
    other = taxel(
        triangle_index=7,
        barycentric_uv=(0.0, 1.0),
        tangent_coefficients=(-1.0, 0.0),
        footprint=s.RectangleFootprint(0.006, 0.003),
    )
    layout = s.MeshTactileLayout(asset=asset, taxels=[taxel(), other])
    value = s.TactileLayoutMetadata(mesh=layout)
    encoded = value.to_bytes()
    assert encoded[4:8] == b"TLAY"
    decoded = s.TactileLayoutMetadata.from_bytes(encoded)
    assert decoded.to_bytes() == encoded
    assert decoded.taxel_count == 2
    layout = decoded.mesh
    asset = layout.asset
    assert layout.asset_type == s.MeshRef.SomaMesh
    assert isinstance(asset, s.SomaMesh)
    assert asset.version == "v0.3.1"
    assert asset.lod == lod
    assert asset.hand_side == side
    assert asset.geometry_sha256 == bytes(range(32))
    first, second = layout.taxels
    assert first.footprint_type == s.TaxelFootprint.RectangleFootprint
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
    mesh = s.MeshTactileLayout(soma_asset(), [taxel()])
    encoded = s.TactileLayoutMetadata(mesh).to_bytes()
    for bad in (mesh.to_bytes(), encoded[:4] + b"WRNG" + encoded[8:]):
        with pytest.raises(
            ValueError, match="invalid TactileLayoutMetadata FlatBuffer"
        ):
            s.TactileLayoutMetadata.from_bytes(bad)


@pytest.mark.parametrize(
    "field, value",
    [
        ("version", ""),
        ("lod", s.SomaLod.UNSPECIFIED),
        ("hand_side", s.SomaHandSide.UNSPECIFIED),
        ("geometry_sha256", b"x" * 31),
        ("geometry_sha256", b"x" * 33),
    ],
)
def test_invalid_soma_mesh(field, value):
    with pytest.raises(ValueError, match=field):
        soma_asset(**{field: value})


@pytest.mark.parametrize("index", [0, np.uint32(42), 2**32 - 1])
def test_triangle_index_preserves_uint32(index):
    mesh = s.MeshTactileLayout(soma_asset(), [taxel(triangle_index=index)])
    encoded = s.TactileLayoutMetadata(mesh).to_bytes()
    anchor = s.TactileLayoutMetadata.from_bytes(encoded).mesh.taxels[0].binding
    gc.collect()
    assert anchor.triangle_index == index


@pytest.mark.parametrize(
    "index, error",
    [
        (-1, ValueError),
        (2**32, ValueError),
        (1.5, TypeError),
        (np.float32(1.5), TypeError),
    ],
)
def test_triangle_index_rejects_overflow_and_truncation(index, error):
    with pytest.raises(error, match="triangle_index"):
        binding(triangle_index=index)


@pytest.mark.parametrize("field", ["barycentric_uv", "tangent_coefficients"])
@pytest.mark.parametrize("values", [(1.0,), (1.0, 0.0, 0.0)])
def test_binding_requires_pairs(field, values):
    with pytest.raises(TypeError, match=field):
        binding(**{field: values})


def test_mesh_taxel_requires_binding_and_footprint():
    with pytest.raises(TypeError, match="footprint"):
        s.MeshTaxel(binding=binding())
    with pytest.raises(TypeError, match="binding"):
        s.MeshTaxel(footprint=s.RectangleFootprint(0.004, 0.002))


def test_mesh_layout_requires_taxels():
    with pytest.raises(ValueError, match="taxels"):
        s.MeshTactileLayout(soma_asset(), [])


@pytest.mark.parametrize(
    "field, value",
    [
        ("barycentric_uv", (0.7, 0.6)),
        ("barycentric_uv", (np.nan, 0.6)),
        ("barycentric_uv", (-0.1, 0.5)),
        ("tangent_coefficients", (2.0, 0.0)),
        ("tangent_coefficients", (1.0, np.inf)),
        ("footprint", s.RectangleFootprint(0.0, 1.0)),
        ("footprint", s.RectangleFootprint(1.0, np.nan)),
    ],
)
def test_mesh_layout_rejects_bad_rows(field, value):
    path = "footprint" if field == "footprint" else rf"binding\.{field}"
    with pytest.raises(ValueError, match=rf"taxels\[1\]\.{path}"):
        s.MeshTactileLayout(soma_asset(), [taxel(), taxel(**{field: value})])
