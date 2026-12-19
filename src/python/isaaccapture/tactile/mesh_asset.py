# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve an asset manifest and verify the mesh before interpreting face indices."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from operator import index
from pathlib import Path, PurePosixPath
import stat
import struct
from threading import Lock
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from isaaccapture.schema import (
    MeshAssetRef,
    MeshBarycentric,
    TactileLayoutMetadata,
)


class MeshAssetError(ValueError):
    """A mesh reference, manifest or loaded asset violated the binding contract."""


class MeshModel(Protocol):
    """Minimum loader output in the manifest's right-handed meter frame."""

    @property
    def reference_vertices_m(self) -> NDArray[np.floating]: ...

    @property
    def faces(self) -> NDArray[np.integer]: ...


MeshLoader = Callable[[Path, Mapping[str, Any], str], MeshModel]


def _canonical_faces(vertex_count: int, faces: ArrayLike) -> NDArray[np.uint32]:
    count = index(vertex_count)
    rows = np.asarray(faces)
    limit = np.iinfo(np.uint32).max
    if isinstance(vertex_count, (bool, np.bool_)) or not 0 < count <= limit:
        raise MeshAssetError("vertex_count must be a positive uint32")
    if rows.ndim != 2 or rows.shape[1] != 3 or not 0 < len(rows) <= limit:
        raise MeshAssetError("faces must have shape (F, 3) with a positive uint32 F")
    if rows.dtype.kind not in "iu" or int(rows.min()) < 0 or int(rows.max()) >= count:
        raise MeshAssetError(
            "faces must contain integer indices within the vertex array"
        )
    if np.any(
        (rows[:, 0] == rows[:, 1])
        | (rows[:, 1] == rows[:, 2])
        | (rows[:, 2] == rows[:, 0])
    ):
        raise MeshAssetError("each face requires three distinct vertex indices")
    return np.ascontiguousarray(rows, dtype="<u4")


def topology_sha256(vertex_count: int, faces: ArrayLike) -> bytes:
    """Hash uint32 LE counts followed by ordered uint32 LE triplets."""
    return _hash_ordered_faces(vertex_count, _canonical_faces(vertex_count, faces))


def _hash_ordered_faces(vertex_count: int, rows: NDArray[np.uint32]) -> bytes:
    digest = sha256(b"isaaccapture.mesh-topology.v1\0")
    digest.update(struct.pack("<II", vertex_count, len(rows)))
    digest.update(memoryview(rows).cast("B"))
    return digest.digest()


def _snapshot(array: NDArray) -> NDArray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class VerifiedMesh:
    reference_vertices_m: NDArray[np.floating]
    faces: NDArray[np.uint32]
    hand_side: str | None
    model_manifest_sha256: bytes
    topology_sha256: bytes
    model: MeshModel

    def validate_binding(self, binding: MeshBarycentric) -> None:
        """Check face bounds and reject degenerate reference triangles."""
        indices = binding.triangle_indices
        outside = np.flatnonzero(indices >= len(self.faces))
        if len(outside):
            row = outside[0]
            raise MeshAssetError(
                f"taxel {row}: triangle index {indices[row]} is outside {len(self.faces)} faces"
            )
        triangles = self.reference_vertices_m[self.faces[indices]].astype(np.float64)
        edge_x = triangles[:, 1] - triangles[:, 0]
        edge_y = triangles[:, 2] - triangles[:, 0]
        length_x = np.linalg.norm(edge_x, axis=1)
        length_y = np.linalg.norm(edge_y, axis=1)
        area2 = np.linalg.norm(np.cross(edge_x, edge_y), axis=1)
        degenerate = np.flatnonzero(
            (length_x <= 1e-8)
            | (area2 <= np.maximum(1e-16, 1e-6 * length_x * length_y))
        )
        if len(degenerate):
            row = degenerate[0]
            raise MeshAssetError(
                f"taxel {row}: reference triangle {indices[row]} is degenerate"
            )


def soma_hand_asset_ref(
    hand_side: str, model_manifest_uri: str | None = None
) -> MeshAssetRef:
    """Construct the reference for the bundled SOMA mid-LOD manifest."""
    from isaaccapture.soma.hand_model import (
        soma_hand_manifest,
        soma_hand_topology_sha256,
    )

    return MeshAssetRef(
        sha256(soma_hand_manifest(hand_side)).digest(),
        soma_hand_topology_sha256(hand_side),
        model_manifest_uri,
    )


def _read_manifest(raw: bytes) -> dict[str, Any]:
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise MeshAssetError("model manifest must contain UTF-8 JSON") from exc
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("version")) is not int
        or manifest["version"] != 1
    ):
        raise MeshAssetError("expected model manifest version 1")
    if not isinstance(manifest.get("backend"), str) or not manifest["backend"]:
        raise MeshAssetError("model manifest must identify a backend")
    if manifest.get("hand_side") not in (None, "left", "right"):
        raise MeshAssetError(
            "model manifest hand_side must be left or right when present"
        )
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise MeshAssetError("model manifest must list its asset file digests")
    for name, digest in manifest["files"].items():
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
            or "\\" in name
            or "\0" in name
        ):
            raise MeshAssetError(
                f"asset path must be relative to the install: {name!r}"
            )
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise MeshAssetError(
                f"expected a lowercase SHA-256 hex digest for {name!r}"
            )
    return manifest


def _file_signature(paths: Iterable[Path]) -> tuple[tuple[int, ...], ...]:
    signature = []
    for path in paths:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise MeshAssetError(f"asset must be a regular file: {path}")
        signature.append(
            (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        )
    return tuple(signature)


class MeshAssetResolver:
    """Resolve local manifests by digest and cache models for one asset install."""

    def __init__(
        self,
        asset_root: str | Path,
        *,
        manifests: Iterable[bytes] = (),
        loaders: Mapping[str, MeshLoader] | None = None,
    ) -> None:
        from isaaccapture.soma.hand_model import load_soma_hand, soma_hand_manifest

        if loaders is not None and "soma-hand" in loaders:
            raise MeshAssetError(
                "the built-in 'soma-hand' backend cannot be overridden"
            )
        self._asset_root = Path(asset_root).resolve()
        raw_manifests = (
            soma_hand_manifest("left"),
            soma_hand_manifest("right"),
            *manifests,
        )
        self._manifests = {
            sha256(raw).digest(): _read_manifest(raw) for raw in raw_manifests
        }
        self._loaders: dict[str, MeshLoader] = {
            "soma-hand": load_soma_hand,
            **(loaders or {}),
        }
        self._cache: dict[
            tuple[bytes, str], tuple[tuple[tuple[int, ...], ...], VerifiedMesh]
        ] = {}
        self._lock = Lock()

    def resolve(
        self,
        ref: MeshAssetRef,
        *,
        expected_side: str | None = None,
        device: str = "cpu",
    ) -> VerifiedMesh:
        """Verify the local files and actual ordered faces before returning a mesh."""
        digest = ref.model_manifest_sha256
        if digest not in self._manifests:
            hint = f" ({ref.model_manifest_uri})" if ref.model_manifest_uri else ""
            raise MeshAssetError(f"unknown model manifest {digest.hex()}{hint}")
        manifest = self._manifests[digest]
        side = manifest.get("hand_side")
        if expected_side is not None and expected_side != side:
            raise MeshAssetError(f"expected hand side {expected_side!r}, got {side!r}")
        backend = manifest["backend"]
        if backend not in self._loaders:
            raise MeshAssetError(f"unsupported mesh backend {backend!r}")

        files = {
            self._asset_root / name: expected
            for name, expected in manifest["files"].items()
        }
        cache_key = (digest, device)
        with self._lock:
            signature = _file_signature(files)
            cached = self._cache.get(cache_key)
            if cached is not None and cached[0] == signature:
                mesh = cached[1]
            else:
                for path, expected in files.items():
                    with path.open("rb") as stream:
                        actual = file_digest(stream, "sha256").hexdigest()
                    if actual != expected:
                        raise MeshAssetError(
                            f"asset SHA-256 mismatch for {path}: expected {expected}, got {actual}"
                        )
                model = self._loaders[backend](self._asset_root, manifest, device)
                vertices = np.asarray(model.reference_vertices_m)
                if (
                    vertices.ndim != 2
                    or vertices.shape[1] != 3
                    or vertices.dtype.kind != "f"
                    or not np.isfinite(vertices).all()
                ):
                    raise MeshAssetError(
                        "reference vertices must be a finite floating-point (V, 3) array"
                    )
                faces = _canonical_faces(len(vertices), model.faces)
                mesh = VerifiedMesh(
                    _snapshot(vertices),
                    _snapshot(faces),
                    side,
                    digest,
                    _hash_ordered_faces(len(vertices), faces),
                    model,
                )
                if _file_signature(files) != signature:
                    raise MeshAssetError(
                        "asset files changed while the mesh was being loaded"
                    )
                self._cache[cache_key] = (signature, mesh)

        expected_topology = ref.topology_sha256
        if mesh.topology_sha256 != expected_topology:
            raise MeshAssetError(
                f"topology SHA-256 mismatch: expected {expected_topology.hex()}, got {mesh.topology_sha256.hex()}"
            )
        return mesh

    def resolve_layout(
        self,
        metadata: TactileLayoutMetadata,
        *,
        layout_id: str,
        expected_side: str | None = None,
        device: str = "cpu",
    ) -> VerifiedMesh:
        """Verify one mesh binding. A layout snapshot requires an explicit layout ID."""
        try:
            layout = metadata.get_layout(layout_id).layout
        except KeyError as exc:
            raise MeshAssetError(f"unknown tactile layout ID {layout_id!r}") from exc
        mesh = self.resolve(layout.asset, expected_side=expected_side, device=device)
        mesh.validate_binding(layout.binding)
        return mesh
