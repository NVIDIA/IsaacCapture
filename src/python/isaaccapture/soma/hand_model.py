# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned SOMA-X hand assets and a prepared upstream layer."""

from __future__ import annotations

from functools import cached_property
from hashlib import file_digest, sha256
from io import BytesIO
from importlib.metadata import PackageNotFoundError, version
from operator import attrgetter
from pathlib import Path
import stat
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .contract import (
    SOMA_REFERENCE_VERSION,
    pose_hand,
    resolve_soma_hand_contract,
    to_numpy,
)

SOMA_VERSION = SOMA_REFERENCE_VERSION
# The neutral model and rig also affect skinning. Pin them locally to the
# release even when two SOMA-X releases ship identical SOMAHand.npz bytes.
_FILE_DIGESTS = {
    "SOMAHand.npz": "233e9225c1da05c6a3dd98107b9f027f2366e3b972bbe67e0d164e5d28619fff",
    "SOMA_neutral.npz": "5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63",
    "SOMA_template_rig.usda": "a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856",
    "SOMA_procedural_transforms.json": "9853e19ab51625ffaa7d9e7ccf0e443272c2740837604e6bacd66604e8edf509",
}
SOMA_HAND_SHA256 = bytes.fromhex(_FILE_DIGESTS["SOMAHand.npz"])


# LOW and XLO are derived from the rig by SOMA-X. These local checks authenticate
# the exact v0.3.1 order, independently of the archive digest carried in TLAY.
_FACE_COUNTS = {"mid": 5692, "low": 1422, "xlo": 258}
_DERIVED_ORDER = {
    ("left", "low"): "e3a09c3b078007aa6c50378acb233c82bf0b3d113f948605e5d4b85b1315bef1",
    (
        "right",
        "low",
    ): "fa7823d43d96eb8ed3829eaca0f8dd8a83ec6ab7e84dbaeae53eb306df9b26f4",
    ("left", "xlo"): "4d806e8097709c39b301f973bae40d0e407f482b5c5c2adec26597cc64eea4e8",
    (
        "right",
        "xlo",
    ): "436ffb5259ef35129aceda19a04ea7353d2c74b7e7db12e4bed479d74aef2f72",
}


def hand_face_count(lod: str) -> int:
    """Allow publishers to check indices without importing SOMA-X."""
    if lod not in _FACE_COUNTS:
        raise ValueError(f"Unsupported SOMA hand LOD: {lod}")
    return _FACE_COUNTS[lod]


def create_hand_layer(
    side: str,
    *,
    asset_root: str | Path | None = None,
    lod: str,
    device: str = "cpu",
    mode: str = "warp",
    repose_to_bind_pose: bool = True,
    global_scale: float = 1.0,
) -> Any:
    """Create a neutral SOMA-X layer in meters. Transport uses Warp and reposes to bind."""
    import soma
    import torch

    root = soma.get_assets_dir() if asset_root is None else asset_root
    layer = soma.SOMAHandLayer(
        data_root=str(root),
        hand_type=side,
        identity_model_type="soma",
        device=device,
        mode=mode,
        output_unit=soma.Unit.METERS,
        lod=lod,
        correctives_model_path=None,
    )
    with torch.no_grad():
        layer.prepare_identity(
            torch.zeros((1, layer.identity_model.num_identity_coeffs), device=device),
            repose_to_bind_pose=repose_to_bind_pose,
            global_scale=global_scale,
        )
    return layer


def _verified_archive(root: Path) -> bytes:
    archive = (root / "SOMAHand.npz").read_bytes()
    for name, expected in _FILE_DIGESTS.items():
        if name == "SOMAHand.npz":
            actual = sha256(archive).hexdigest()
        else:
            with (root / name).open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(
                f"{name} SHA-256 mismatch: expected {expected}, got {actual}"
            )
    return archive


def _check_order(layer, archive: bytes, faces: NDArray) -> int:
    side, lod = layer.hand_type, layer.lod
    ids = to_numpy(layer.hand_vert_ids)
    if ids.ndim != 1 or faces.shape != (hand_face_count(lod), 3):
        raise ValueError("Invalid SOMA hand topology dimensions")
    for indices, limit in ((ids, np.iinfo(np.int32).max + 1), (faces, len(ids))):
        if (
            indices.dtype.kind not in "iu"
            or (indices < 0).any()
            or (indices >= limit).any()
        ):
            raise ValueError("Invalid SOMA hand vertex indices")
    if lod == "mid":
        with np.load(BytesIO(archive), allow_pickle=False) as data:
            if not np.array_equal(ids, data[f"{side}_vert_ids"]):
                raise ValueError("SOMA hand vertex order differs from SOMAHand.npz")
            if not np.array_equal(faces, data[f"{side}_triangles"]):
                raise ValueError("SOMA hand face order differs from SOMAHand.npz")
    else:
        # The release fixes the face count. Hash the ordered body vertex IDs
        # followed by the ordered face triples as little-endian int32.
        digest = sha256(ids.astype("<i4").tobytes())
        digest.update(faces.astype("<i4").tobytes())
        if digest.hexdigest() != _DERIVED_ORDER[side, lod]:
            raise ValueError(
                f"SOMA {side} {lod} index order differs from {SOMA_VERSION}"
            )
    return len(ids)


def _readonly_copy(array: NDArray) -> NDArray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


class SomaHandModel:
    """One verified, prepared identity. Calls share the layer, never the fit state."""

    def __init__(self, layer: Any, archive: bytes, side: str, lod: str) -> None:
        self._reference_pose = resolve_soma_hand_contract(layer, side)
        if layer.lod != lod:
            raise ValueError(f"expected SOMA LOD {lod}, got {layer.lod}")
        self._layer = layer
        self._lock = Lock()
        self._archive = archive
        self._articulation = None
        self._faces = _readonly_copy(to_numpy(layer.faces))
        count = _check_order(layer, archive, self._faces)
        reference = self.pose_vertices(np.tile(np.eye(3, dtype=np.float32), (25, 1, 1)))
        if reference.shape != (count, 3) or not np.isfinite(reference).all():
            raise ValueError("invalid SOMA hand reference vertices")
        self._reference_vertices_m = _readonly_copy(reference)

    @property
    def hand_side(self) -> str:
        return self._layer.hand_type

    @property
    def lod(self) -> str:
        return self._layer.lod

    @property
    def faces(self) -> NDArray[np.integer]:
        return self._faces

    @property
    def reference_vertices_m(self) -> NDArray[np.floating]:
        return self._reference_vertices_m

    @cached_property
    def skinning_weights(self) -> NDArray[np.floating]:
        """Vertex influences in the common 25-joint SOMA hand order across LODs."""
        return _readonly_copy(to_numpy(self._layer.skinning_weights))

    def pose_vertices(
        self, rotations: ArrayLike, wrist_translation_m: ArrayLike = (0.0, 0.0, 0.0)
    ) -> NDArray[np.floating]:
        """Skin one frame of 25 reference-relative rotations with wrist translation in meters."""
        import torch

        matrices = np.asarray(rotations, dtype=np.float32)
        translation = np.asarray(wrist_translation_m, dtype=np.float32)
        if matrices.shape != (25, 3, 3) or not np.isfinite(matrices).all():
            raise ValueError("expected 25 finite SOMA rotation matrices")
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("expected a finite wrist translation in meters")
        device = self._layer.bind_pose_world.device
        with self._lock, torch.no_grad():
            output = pose_hand(
                self._layer,
                torch.tensor(matrices, device=device).unsqueeze(0),
                torch.tensor(translation, device=device).unsqueeze(0),
                self._reference_pose,
                fk_only=False,
            )
            return to_numpy(output["vertices"][0])

    def create_pose_optimizer(self, *, steps: int):
        """Share the verified decoder, with independent optimization state per stream."""
        try:
            from soma_hand_fitting import HandArticulation
            from soma_hand_fitting.live import PoseOptimizer
        except ModuleNotFoundError as exc:
            if exc.name != "soma_hand_fitting":
                raise
            raise ImportError(
                "Live fitting requires the separate src/python/soma_hand_fitting package"
            ) from exc

        with self._lock:
            if self._articulation is None:
                with np.load(BytesIO(self._archive), allow_pickle=False) as data:
                    self._articulation = HandArticulation(
                        self._layer, data, lock=self._lock
                    )
        return PoseOptimizer(self._articulation, steps)


class SomaHandLoader:
    """Cache verified identities per installation, side, LOD, scale and device."""

    def __init__(self, asset_root: str | Path | None = None) -> None:
        self._asset_root = (
            Path(asset_root).expanduser().resolve() if asset_root is not None else None
        )
        self._models: dict[tuple[str, str, str, float], SomaHandModel] = {}
        self._signature = None
        self._lock = Lock()

    @cached_property
    def _root(self) -> Path:
        # Defer imports and downloads until a valid reference needs a model.
        required = SOMA_VERSION.removeprefix("v")
        try:
            installed = version("py-soma-x")
        except PackageNotFoundError:
            installed = "no installed package"
        if installed != required:
            raise ImportError(
                f"SOMA mesh resolution requires py-soma-x=={required}; found {installed}"
            )
        if self._asset_root is not None:
            return self._asset_root
        import soma

        return Path(soma.get_assets_dir(revision=SOMA_VERSION))

    def _file_signature(self) -> tuple[tuple[int, ...], ...]:
        attributes = attrgetter(
            "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"
        )
        signature = []
        for name in _FILE_DIGESTS:
            path = self._root / name
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"expected a regular SOMA asset file: {path}")
            signature.append(attributes(info))
        return tuple(signature)

    def load(
        self,
        hand_side: str,
        *,
        device: str = "cpu",
        lod: str = "mid",
        global_scale: float = 1.0,
    ) -> SomaHandModel:
        if hand_side not in ("left", "right"):
            raise ValueError("SOMA hand side must be left or right")
        hand_face_count(lod)
        if not np.isfinite(global_scale) or global_scale <= 0:
            raise ValueError("SOMA scale must be finite and positive")
        key = (hand_side, lod, device, global_scale)
        with self._lock:
            signature = self._file_signature()
            if signature != self._signature:
                self._models.clear()
                self._archive = _verified_archive(self._root)
                self._signature = signature
            if key not in self._models:
                layer = create_hand_layer(
                    hand_side,
                    asset_root=self._root,
                    lod=lod,
                    device=device,
                    mode="torch",
                    repose_to_bind_pose=False,
                    global_scale=global_scale,
                )
                model = SomaHandModel(layer, self._archive, hand_side, lod)
                if self._file_signature() != signature:
                    raise ValueError("SOMA asset files changed while loading")
                self._models[key] = model
            return self._models[key]
