# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual reference, file and index checks without requiring PyTorch."""

from hashlib import sha256
import sys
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


def test_both_sides_share_the_release_archive():
    left = soma_hand_asset_ref("left")
    right = soma_hand_asset_ref("right")
    assert left.version == right.version == "v0.3.1"
    assert left.lod == right.lod == s.SomaLod.MID
    assert left.hand_side == s.SomaHandSide.LEFT
    assert right.hand_side == s.SomaHandSide.RIGHT
    assert (
        left.geometry_sha256
        == right.geometry_sha256
        == bytes.fromhex(
            "233e9225c1da05c6a3dd98107b9f027f2366e3b972bbe67e0d164e5d28619fff"
        )
    )


@pytest.fixture
def installation(tmp_path, monkeypatch):
    archive = tmp_path / "SOMAHand.npz"
    np.savez(
        archive,
        left_triangles=FACES[:, [0, 2, 1]],
        right_triangles=FACES,
        left_vert_ids=VERTEX_IDS,
        right_vert_ids=VERTEX_IDS,
    )
    digest = sha256(archive.read_bytes()).digest()
    monkeypatch.setattr(mesh_asset, "SOMA_HAND_SHA256", digest)
    monkeypatch.setitem(hand_model._FILE_DIGESTS, archive.name, digest.hex())
    for name in hand_model._FILE_DIGESTS:
        if name != archive.name:
            content = name.encode()
            (tmp_path / name).write_bytes(content)
            monkeypatch.setitem(
                hand_model._FILE_DIGESTS, name, sha256(content).hexdigest()
            )

    layers = {side: Mock(hand_type=side) for side in ("left", "right")}
    for side, layer in layers.items():
        layer.hand_vert_ids.detach().cpu().numpy.return_value = VERTEX_IDS
        layer.faces.detach().cpu().numpy.return_value = (
            FACES if side == "right" else FACES[:, [0, 2, 1]]
        )

    def prepare(root, side, device):
        assert root == tmp_path
        return layers[side], None

    monkeypatch.setattr(hand_model, "_prepare_layer", prepare)
    monkeypatch.setattr(
        hand_model.SomaHandModel, "pose_vertices", lambda self, rotations: VERTICES
    )
    return MeshAssetResolver(tmp_path), layers


@pytest.fixture
def get_assets_dir(tmp_path, monkeypatch):
    soma = Mock()
    soma.get_assets_dir.return_value = tmp_path
    monkeypatch.setitem(sys.modules, "soma", soma)
    monkeypatch.setattr(hand_model, "version", lambda name: "0.3.1")
    return soma.get_assets_dir


def test_default_assets_are_resolved_once_after_reference_validation(
    installation, tmp_path, get_assets_dir
):
    resolver = MeshAssetResolver()
    ref = soma_hand_asset_ref("right")
    with pytest.raises(MeshAssetError, match="hand side"):
        resolver.resolve(ref, expected_side="left")
    get_assets_dir.assert_not_called()

    right = resolver.resolve(ref)
    assert resolver.resolve(ref) is right
    assert resolver.resolve(soma_hand_asset_ref("left")).hand_side == "left"
    get_assets_dir.assert_called_once_with(revision="v0.3.1")

    (tmp_path / "SOMA_neutral.npz").write_bytes(b"corrupt")
    with pytest.raises(MeshAssetError, match="SHA-256 mismatch"):
        resolver.resolve(ref)


def test_wrong_runtime_rejected_before_download(get_assets_dir, monkeypatch):
    monkeypatch.setattr(hand_model, "version", lambda name: "0.3.0")
    with pytest.raises(ImportError, match=r"py-soma-x==0\.3\.1"):
        MeshAssetResolver().resolve(soma_hand_asset_ref("right"))
    get_assets_dir.assert_not_called()


def test_asset_lookup_can_retry_after_failure(installation, tmp_path, get_assets_dir):
    get_assets_dir.side_effect = [OSError("offline"), tmp_path]
    resolver = MeshAssetResolver()
    ref = soma_hand_asset_ref("right")
    with pytest.raises(OSError, match="offline"):
        resolver.resolve(ref)
    assert resolver.resolve(ref).hand_side == "right"


def test_reference_checked_on_cache_hits(installation):
    resolver, _ = installation
    ref = soma_hand_asset_ref("right")
    model = resolver.resolve(ref, expected_side="right")
    assert resolver.resolve(ref) is model
    with pytest.raises(MeshAssetError, match="hand side"):
        resolver.resolve(ref, expected_side="left")
    for version, lod, digest, error in [
        ("v0.3.0", ref.lod, ref.geometry_sha256, "version"),
        (ref.version, s.SomaLod.LOW, ref.geometry_sha256, "LOD"),
        (ref.version, s.SomaLod.XLO, ref.geometry_sha256, "LOD"),
        (ref.version, ref.lod, bytes(32), "SHA-256"),
    ]:
        with pytest.raises(MeshAssetError, match=error):
            resolver.resolve(s.SomaMesh(version, lod, ref.hand_side, digest))
    left = resolver.resolve(soma_hand_asset_ref("left"))
    assert left.hand_side == "left"
    np.testing.assert_array_equal(left.faces, FACES[:, [0, 2, 1]])
    assert resolver.resolve(ref, device="cuda") is not model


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


@pytest.mark.parametrize(
    "field, changed",
    [
        ("faces", FACES[::-1]),
        ("faces", FACES[:, [1, 2, 0]]),
        ("faces", FACES[:, [0, 2, 1]]),
        ("hand_vert_ids", VERTEX_IDS[::-1]),
    ],
)
def test_loader_rejects_reordered_mesh(installation, field, changed):
    resolver, layers = installation
    getattr(layers["right"], field).detach().cpu().numpy.return_value = changed
    with pytest.raises(MeshAssetError, match="order differs"):
        resolver.resolve(soma_hand_asset_ref("right"))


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
    assert model.hand_side == "right"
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
