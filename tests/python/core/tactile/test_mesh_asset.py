# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256
import json
from types import SimpleNamespace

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
from isaaccapture.soma import soma_hand_manifest
from isaaccapture.tactile import (
    MeshAssetError,
    MeshAssetResolver,
    soma_hand_asset_ref,
    topology_sha256,
)


VERTICES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
FILE_CONTENT = b"local test mesh"


def test_topology_digest_preserves_both_orders_and_vertex_count():
    expected = "b468716e385dcead32cd9c41321b71ae903d2c491abdd2f6598a897c58d5d134"
    assert topology_sha256(4, FACES).hex() == expected
    assert topology_sha256(4, np.asfortranarray(FACES, dtype=">i8")).hex() == expected
    assert topology_sha256(4, FACES[::-1]).hex() != expected
    assert topology_sha256(4, FACES[:, [1, 2, 0]]).hex() != expected
    assert topology_sha256(4, FACES[:, [0, 2, 1]]).hex() != expected
    assert topology_sha256(5, FACES).hex() != expected


@pytest.mark.parametrize(
    "faces", [[[0, 1, 4]], [[0, 1, -1]], [[0, 0, 1]], [[0.0, 1.0, 2.0]]]
)
def test_topology_digest_rejects_invalid_faces(faces):
    with pytest.raises(MeshAssetError, match=r"faces|face requires"):
        topology_sha256(4, faces)


def test_builtin_manifest_and_topology_identities_are_independent():
    left = soma_hand_asset_ref("left")
    right = soma_hand_asset_ref("right")
    assert left.model_manifest_sha256 == sha256(soma_hand_manifest("left")).digest()
    assert right.model_manifest_sha256 == sha256(soma_hand_manifest("right")).digest()
    assert left.model_manifest_sha256 != right.model_manifest_sha256
    assert left.topology_sha256 != right.topology_sha256
    assert json.loads(soma_hand_manifest("right"))["lod"] == "mid"


def test_resolver_protects_builtin_loader(tmp_path):
    with pytest.raises(MeshAssetError, match="backend cannot be overridden"):
        MeshAssetResolver(tmp_path, loaders={"soma-hand": lambda *_: None})


def mock_install(tmp_path, faces=FACES, vertices=VERTICES):
    asset_file = tmp_path / "mesh.data"
    asset_file.write_bytes(FILE_CONTENT)
    raw = json.dumps(
        {
            "version": 1,
            "backend": "test-mesh",
            "hand_side": "right",
            "files": {asset_file.name: sha256(FILE_CONTENT).hexdigest()},
        }
    ).encode()
    calls = []

    def loader(root, manifest, device):
        assert root == tmp_path
        assert manifest["hand_side"] == "right"
        calls.append(device)
        return SimpleNamespace(reference_vertices_m=vertices, faces=faces)

    ref = MeshAssetRef(sha256(raw).digest(), topology_sha256(len(vertices), FACES))
    resolver = MeshAssetResolver(
        tmp_path, manifests=[raw], loaders={"test-mesh": loader}
    )
    return asset_file, ref, resolver, calls


def test_resolver_verifies_both_digests_and_caches_verified_files(tmp_path):
    asset_file, ref, resolver, calls = mock_install(tmp_path)
    mesh = resolver.resolve(ref, expected_side="right")
    np.testing.assert_array_equal(mesh.faces, FACES)
    np.testing.assert_array_equal(mesh.reference_vertices_m, VERTICES)
    assert not mesh.faces.flags.writeable
    assert not mesh.reference_vertices_m.flags.writeable
    assert resolver.resolve(ref, expected_side="right") is mesh
    assert calls == ["cpu"]
    with pytest.raises(MeshAssetError, match="expected hand side"):
        resolver.resolve(ref, expected_side="left")
    with pytest.raises(MeshAssetError, match="unknown model manifest"):
        resolver.resolve(MeshAssetRef(bytes(32), ref.topology_sha256))
    with pytest.raises(MeshAssetError, match="topology SHA-256 mismatch"):
        resolver.resolve(MeshAssetRef(ref.model_manifest_sha256, bytes(32)))
    assert calls == ["cpu"]
    asset_file.write_bytes(b"tampered")
    with pytest.raises(MeshAssetError, match="asset SHA-256 mismatch"):
        resolver.resolve(ref)
    assert calls == ["cpu"]
    asset_file.write_bytes(FILE_CONTENT)
    assert resolver.resolve(ref) is not mesh
    assert calls == ["cpu", "cpu"]
    asset_file.unlink()
    with pytest.raises(FileNotFoundError, match=r"mesh\.data"):
        resolver.resolve(ref)


@pytest.mark.parametrize("changed_faces", [FACES[::-1], FACES[:, [0, 2, 1]]])
def test_resolver_rejects_changed_loaded_face_order(tmp_path, changed_faces):
    _, ref, resolver, _ = mock_install(tmp_path, faces=changed_faces)
    with pytest.raises(MeshAssetError, match="topology SHA-256 mismatch"):
        resolver.resolve(ref)


def mesh_binding(face_index):
    return MeshBarycentric(
        np.array([face_index]),
        [[0.25, 0.5]],
        [[0.0, 1.0]],
        [RectangleFootprint(0.004, 0.002)],
    )


def layout_entry(layout_id, ref, face_index):
    return TactileLayoutEntry(
        layout_id, MeshTactileLayout(ref, mesh_binding(face_index))
    )


def test_resolve_layout_checks_binding_face_bounds(tmp_path):
    _, ref, resolver, _ = mock_install(tmp_path)
    snapshot = TactileLayoutMetadata(
        [layout_entry("valid", ref, 1), layout_entry("bad", ref, 2)]
    )
    assert resolver.resolve_layout(snapshot, layout_id="valid").hand_side == "right"
    with pytest.raises(MeshAssetError, match="taxel 0: triangle index 2"):
        resolver.resolve_layout(snapshot, layout_id="bad")


def test_resolve_layout_rejects_degenerate_reference_triangle(tmp_path):
    vertices = VERTICES.copy()
    vertices[2] = [2, 0, 0]
    _, ref, resolver, _ = mock_install(tmp_path, vertices=vertices)
    snapshot = TactileLayoutMetadata(
        [layout_entry("valid", ref, 1), layout_entry("degenerate", ref, 0)]
    )
    with pytest.raises(MeshAssetError, match="reference triangle 0 is degenerate"):
        resolver.resolve_layout(snapshot, layout_id="degenerate")
    assert resolver.resolve_layout(snapshot, layout_id="valid").hand_side == "right"


def test_resolve_layout_selects_an_explicit_alternative(tmp_path):
    _, ref, resolver, calls = mock_install(tmp_path)
    missing_ref = MeshAssetRef(bytes(32), ref.topology_sha256)
    snapshot = TactileLayoutMetadata(
        [
            layout_entry("uninstalled", missing_ref, 0),
            layout_entry("selected", ref, 1),
            layout_entry("bad-face", ref, 2),
        ]
    )
    decoded = TactileLayoutMetadata.from_bytes(snapshot.to_bytes())

    with pytest.raises(TypeError, match="layout_id"):
        resolver.resolve_layout(decoded)
    with pytest.raises(MeshAssetError, match="unknown tactile layout ID 'absent'"):
        resolver.resolve_layout(decoded, layout_id="absent")
    assert not calls

    mesh = resolver.resolve_layout(decoded, layout_id="selected", expected_side="right")
    assert mesh.model_manifest_sha256 == ref.model_manifest_sha256
    assert calls == ["cpu"]
    with pytest.raises(MeshAssetError, match="unknown model manifest"):
        resolver.resolve_layout(decoded, layout_id="uninstalled")
    with pytest.raises(MeshAssetError, match="taxel 0: triangle index 2"):
        resolver.resolve_layout(decoded, layout_id="bad-face")
    assert calls == ["cpu"]
