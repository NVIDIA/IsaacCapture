# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve stored mesh references against a small stand-in installation."""

from hashlib import sha256
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from isaaccapture import schema as s
from isaaccapture.soma import hand_model
from isaaccapture.tactile import (
    MeshAssetError,
    MeshAssetResolver,
    mesh_asset,
    soma_hand_asset_ref,
)


VERTICES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
FACES = np.array([[0, 1, 2], [0, 2, 3]])
VERTEX_IDS = np.array([10, 20, 30, 40])


@pytest.fixture
def get_assets_dir(tmp_path, monkeypatch):
    lookup = Mock(return_value=tmp_path)
    monkeypatch.setitem(sys.modules, "soma", SimpleNamespace(get_assets_dir=lookup))
    monkeypatch.setattr(hand_model, "version", lambda name: "0.3.1")
    return lookup


@pytest.fixture
def installation(tmp_path, monkeypatch, get_assets_dir):
    archive = tmp_path / "SOMAHand.npz"
    np.savez(
        archive,
        left_triangles=FACES[:, [0, 2, 1]],
        right_triangles=FACES,
        left_vert_ids=VERTEX_IDS,
        right_vert_ids=VERTEX_IDS,
    )
    for name in hand_model._FILE_DIGESTS:
        path = tmp_path / name
        if path != archive:
            path.write_bytes(name.encode())
        monkeypatch.setitem(
            hand_model._FILE_DIGESTS, name, sha256(path.read_bytes()).hexdigest()
        )
    monkeypatch.setattr(
        mesh_asset, "SOMA_HAND_SHA256", sha256(archive.read_bytes()).digest()
    )
    monkeypatch.setitem(hand_model._FACE_COUNTS, "mid", len(FACES))
    layers = {side: Mock(hand_type=side, lod="mid") for side in ("left", "right")}
    for side, layer in layers.items():
        layer.rig_data = {"joint_names": [s.SomaHandJoint(i).name for i in range(25)]}
        layer.joint_parent_ids = np.array(
            [0, *(0 if i in (1, 5, 10, 15, 20) else i - 1 for i in range(1, 25))]
        )
        layer.output_unit.meters_per_unit = 1.0
        layer.get_reference_pose.return_value = np.tile(np.eye(3), (25, 1, 1))
        layer.hand_vert_ids = VERTEX_IDS
        layer.faces = FACES if side == "right" else FACES[:, [0, 2, 1]]

    monkeypatch.setattr(hand_model, "create_hand_layer", lambda side, **_: layers[side])
    monkeypatch.setattr(
        hand_model.SomaHandModel, "pose_vertices", lambda self, rotations: VERTICES
    )
    return MeshAssetResolver(tmp_path), layers


def test_failed_default_lookup_can_be_retried(installation, tmp_path, get_assets_dir):
    resolver = MeshAssetResolver()
    ref = soma_hand_asset_ref("right")
    get_assets_dir.side_effect = [OSError("offline"), tmp_path]
    with pytest.raises(OSError, match="offline"):
        resolver.resolve(ref)
    model = resolver.resolve(ref)
    assert resolver.resolve(ref) is model
    assert resolver.resolve(ref, device="cuda") is not model
    assert resolver.resolve(soma_hand_asset_ref("left")).hand_side == "left"
    # The release tag selects the pinned files on the asset host.
    get_assets_dir.assert_called_with(revision="v0.3.1")


def test_wrong_runtime_rejected_before_download(get_assets_dir, monkeypatch):
    monkeypatch.setattr(hand_model, "version", lambda name: "0.3.0")
    with pytest.raises(ImportError, match=r"py-soma-x==0\.3\.1"):
        MeshAssetResolver().resolve(soma_hand_asset_ref("right"))
    get_assets_dir.assert_not_called()


def test_mismatched_reference_is_rejected_after_a_successful_load(installation):
    resolver, _ = installation
    ref = soma_hand_asset_ref("right")
    assert ref.lod == s.SomaLod.MID and ref.hand_side == s.SomaHandSide.RIGHT
    resolver.resolve(ref, expected_side="right")
    with pytest.raises(MeshAssetError, match="hand side"):
        resolver.resolve(ref, expected_side="left")
    for version, digest, error in [
        ("v0.3.0", ref.geometry_sha256, "version"),
        (ref.version, bytes(32), "SHA-256"),
    ]:
        with pytest.raises(MeshAssetError, match=error):
            resolver.resolve(s.SomaMesh(version, ref.lod, ref.hand_side, digest))


@pytest.mark.parametrize("name", ["SOMAHand.npz", "SOMA_neutral.npz"])
def test_cache_revalidates_changed_installation(
    installation, tmp_path, name, get_assets_dir
):
    resolver, _ = installation
    asset = tmp_path / name
    original = asset.read_bytes()
    ref = soma_hand_asset_ref("right")
    model = resolver.resolve(ref)
    asset.write_bytes(original + b"changed")
    with pytest.raises(MeshAssetError, match="SHA-256 mismatch"):
        resolver.resolve(ref)
    asset.write_bytes(original)
    assert resolver.resolve(ref) is not model
    asset.unlink()
    with pytest.raises(FileNotFoundError):
        resolver.resolve(ref)
    get_assets_dir.assert_not_called()


def test_loader_does_not_cache_a_layer_when_files_change_during_load(
    installation, tmp_path, monkeypatch
):
    resolver, layers = installation
    path = tmp_path / "SOMA_neutral.npz"
    original = path.read_bytes()

    def load(side, **kwargs):
        path.write_bytes(original + b"changed")
        return layers[side]

    with monkeypatch.context() as patch:
        patch.setattr(hand_model, "create_hand_layer", load)
        with pytest.raises(MeshAssetError, match="changed while loading"):
            resolver.resolve(soma_hand_asset_ref("right"))
    with pytest.raises(MeshAssetError, match="SHA-256 mismatch"):
        resolver.resolve(soma_hand_asset_ref("right"))


@pytest.mark.parametrize(
    "lod, field, changed, error",
    [
        (s.SomaLod.MID, "faces", FACES[::-1], "order differs"),
        (s.SomaLod.MID, "hand_vert_ids", VERTEX_IDS[::-1], "order differs"),
        (s.SomaLod.LOW, "faces", FACES[:, [1, 2, 0]], "order differs"),
        (s.SomaLod.XLO, "faces", FACES[:, [0, 2, 1]], "order differs"),
        (s.SomaLod.XLO, "hand_vert_ids", VERTEX_IDS[::-1], "order differs"),
        # Both inputs become the expected face array if cast to int32 first.
        (s.SomaLod.LOW, "faces", FACES.astype(float), "indices"),
        (s.SomaLod.XLO, "faces", FACES + 2**32, "indices"),
    ],
)
def test_loader_rejects_invalid_topology(
    installation, field, changed, lod, error, monkeypatch
):
    resolver, layers = installation
    name = lod.name.lower()
    layers["right"].lod = name
    if lod != s.SomaLod.MID:
        monkeypatch.setitem(hand_model._FACE_COUNTS, name, len(FACES))
        ordered = np.concatenate([VERTEX_IDS, FACES.ravel()]).astype("<i4").tobytes()
        monkeypatch.setitem(
            hand_model._DERIVED_ORDER, ("right", name), sha256(ordered).hexdigest()
        )
    setattr(layers["right"], field, changed)
    with pytest.raises(MeshAssetError, match=error):
        resolver.resolve(soma_hand_asset_ref("right", lod=lod))


def layout(*face_indices):
    rectangle = s.RectangleFootprint(0.004, 0.002)
    taxels = [
        s.MeshTaxel(s.BarycentricBinding(index, (0.25, 0.5), (0, 1)), rectangle)
        for index in face_indices
    ]
    return s.MeshTactileLayout(soma_hand_asset_ref("right"), taxels)


def test_resolve_decoded_layout(installation):
    resolver, _ = installation
    snapshot = s.TactileLayoutMetadata(layout(1, 0, 1))
    decoded = s.TactileLayoutMetadata.from_bytes(snapshot.to_bytes())
    model = resolver.resolve_layout(decoded.mesh, expected_side="right")
    assert model.hand_side == "right" and model.lod == "mid"
    np.testing.assert_array_equal(model.faces, FACES)
    np.testing.assert_array_equal(model.reference_vertices_m, VERTICES)
    assert not model.faces.flags.writeable
    assert not model.reference_vertices_m.flags.writeable
    with pytest.raises(MeshAssetError, match="taxel 2: triangle index 2"):
        resolver.resolve_layout(layout(1, 0, 2))


def test_rejects_degenerate_reference_triangle(installation, monkeypatch):
    resolver, _ = installation
    vertices = VERTICES.copy()
    vertices[2] = [2, 0, 0]
    monkeypatch.setattr(
        hand_model.SomaHandModel, "pose_vertices", lambda self, rotations: vertices
    )
    with pytest.raises(MeshAssetError, match="reference triangle 0 is degenerate"):
        resolver.resolve_layout(layout(0))


def test_reject_unknown_configuration_before_lookup(get_assets_dir):
    with pytest.raises(MeshAssetError, match="LOD"):
        soma_hand_asset_ref("left", lod=s.SomaLod.UNSPECIFIED)
    loader = hand_model.SomaHandLoader()
    with pytest.raises(ValueError, match="LOD"):
        loader.load("left", lod="invalid")
    for value in [0, -1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="scale"):
            loader.load("right", global_scale=value)
    get_assets_dir.assert_not_called()


@pytest.mark.parametrize("side", ["left", "right"])
def test_release_topologies_and_scale_are_isolated(side):
    root = os.getenv("SOMA_ASSETS")
    if not root:
        pytest.skip("Set SOMA_ASSETS for the v0.3.1 assets")
    resolver = MeshAssetResolver(root)
    for lod, vertices, faces in [
        (s.SomaLod.MID, 2859, 5692),
        (s.SomaLod.LOW, 718, 1422),
        (s.SomaLod.XLO, 134, 258),
    ]:
        ref = soma_hand_asset_ref(side, lod=lod)
        model = resolver.resolve(ref)
        assert model.lod == lod.name.lower()
        assert model.reference_vertices_m.shape == (vertices, 3)
        assert model.faces.shape == (faces, 3)
        assert model.skinning_weights.shape == (vertices, 25)
        assert not model.skinning_weights.flags.writeable
    loader = hand_model.SomaHandLoader(root)
    original = loader.load(side)
    scaled = loader.load(side, global_scale=1.12)
    np.testing.assert_allclose(
        scaled.reference_vertices_m, original.reference_vertices_m * 1.12, atol=1e-5
    )
