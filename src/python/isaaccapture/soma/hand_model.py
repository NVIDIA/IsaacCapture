# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned SOMA-X hand assets and a prepared upstream layer."""

from __future__ import annotations

from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from operator import attrgetter
from pathlib import Path
import stat
from threading import Lock
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

SOMA_VERSION = "v0.3.1"
_REFERENCE_POSE_ID = "t_pose_world__v0.2.0"
# The neutral model and rig also affect skinning. Pin them locally to the
# release even when two SOMA-X releases ship identical SOMAHand.npz bytes.
_FILE_DIGESTS = {
    "SOMAHand.npz": "233e9225c1da05c6a3dd98107b9f027f2366e3b972bbe67e0d164e5d28619fff",
    "SOMA_neutral.npz": "5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63",
    "SOMA_template_rig.usda": "a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856",
    "SOMA_procedural_transforms.json": "9853e19ab51625ffaa7d9e7ccf0e443272c2740837604e6bacd66604e8edf509",
}
SOMA_HAND_SHA256 = bytes.fromhex(_FILE_DIGESTS["SOMAHand.npz"])


def _readonly_copy(array: NDArray) -> NDArray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


class SomaHandModel:
    """Prepared neutral hand with an immutable reference mesh and a posed-mesh API."""

    def __init__(self, layer: Any, reference_pose: Any) -> None:
        self._layer = layer
        self._reference_pose = reference_pose
        self._lock = Lock()
        self._faces = _readonly_copy(layer.faces.detach().cpu().numpy())
        reference = self.pose_vertices(np.tile(np.eye(3, dtype=np.float32), (25, 1, 1)))
        self._reference_vertices_m = _readonly_copy(reference)

    @property
    def hand_side(self) -> str:
        return self._layer.hand_type

    @property
    def faces(self) -> NDArray[np.integer]:
        return self._faces

    @property
    def reference_vertices_m(self) -> NDArray[np.floating]:
        return self._reference_vertices_m

    def pose_vertices(
        self, rotations: ArrayLike, wrist_translation_m: ArrayLike = (0.0, 0.0, 0.0)
    ) -> NDArray[np.floating]:
        """Skin one frame from (25, 3, 3) SOMA rotation matrices and wrist translation."""
        import torch

        matrices = np.asarray(rotations, dtype=np.float32)
        translation = np.asarray(wrist_translation_m, dtype=np.float32)
        if matrices.shape != (25, 3, 3) or not np.isfinite(matrices).all():
            raise ValueError("expected 25 finite SOMA rotation matrices")
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("expected a finite wrist translation in meters")

        device = self._layer.bind_pose_world.device
        with self._lock, torch.no_grad():
            output = self._layer.pose(
                torch.tensor(matrices, device=device).unsqueeze(0),
                pose2rot=False,
                global_translation=torch.tensor(translation, device=device).unsqueeze(
                    0
                ),
                reference_pose=self._reference_pose,
                apply_correctives=False,
            )
            return output["vertices"][0].detach().cpu().numpy()


def _soma_runtime() -> ModuleType:
    runtime_version = SOMA_VERSION.removeprefix("v")
    requirement = f"py-soma-x=={runtime_version}"
    try:
        installed_version = version("py-soma-x")
    except PackageNotFoundError as exc:
        raise ImportError(f"SOMA mesh resolution requires {requirement}") from exc
    if installed_version != runtime_version:
        raise ImportError(
            f"SOMA mesh resolution requires {requirement}; found {installed_version}"
        )

    import soma

    return soma


def _prepare_layer(asset_root: Path, side: str, device: str) -> tuple[Any, Any]:
    soma = _soma_runtime()
    import torch

    layer = soma.SOMAHandLayer(
        data_root=asset_root,
        hand_type=side,
        device=device,
        identity_model_type="soma",
        mode="torch",
        output_unit=soma.Unit.METERS,
        lod="mid",
        correctives_model_path=None,
    )
    if (
        layer.hand_type != side
        or layer.lod != "mid"
        or layer.output_unit != soma.Unit.METERS
    ):
        raise ValueError(f"expected a mid-LOD {side} SOMA hand in meters")
    reference_pose = layer.get_reference_pose(reference_id=_REFERENCE_POSE_ID)
    with torch.no_grad():
        layer.prepare_identity(
            torch.zeros((1, layer.identity_model.num_identity_coeffs), device=device),
            repose_to_bind_pose=False,
            global_scale=1.0,
        )
    return layer, reference_pose


def _load_soma_hand(asset_root: Path, side: str, device: str) -> SomaHandModel:
    layer, reference_pose = _prepare_layer(asset_root, side, device)
    model = SomaHandModel(layer, reference_pose)
    # Mid LOD stores both ordered tables directly in the verified archive.
    with np.load(asset_root / "SOMAHand.npz", allow_pickle=False) as archive:
        vertex_ids = archive[f"{side}_vert_ids"]
        faces = archive[f"{side}_triangles"]
    if not np.array_equal(layer.hand_vert_ids.detach().cpu().numpy(), vertex_ids):
        raise ValueError("SOMA hand vertex order differs from SOMAHand.npz")
    if not np.array_equal(model.faces, faces):
        raise ValueError("SOMA hand face order differs from SOMAHand.npz")
    vertices = model.reference_vertices_m
    if vertices.shape != (len(vertex_ids), 3) or not np.isfinite(vertices).all():
        raise ValueError("invalid SOMA hand reference vertices")
    return model


class SomaHandLoader:
    """Load verified MID hands from a local directory or the SOMA-X cache."""

    def __init__(self, asset_root: str | Path | None = None) -> None:
        self._root = (
            Path(asset_root).expanduser().resolve() if asset_root is not None else None
        )
        self._models: dict[tuple[str, str], SomaHandModel] = {}
        self._signature = None
        self._lock = Lock()

    @staticmethod
    def _file_signature(root: Path) -> tuple[tuple[int, ...], ...]:
        attributes = attrgetter(
            "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"
        )
        signature = []
        for name in _FILE_DIGESTS:
            path = root / name
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"expected a regular SOMA asset file: {path}")
            signature.append(attributes(info))
        return tuple(signature)

    def load(self, hand_side: str, *, device: str = "cpu") -> SomaHandModel:
        if hand_side not in ("left", "right"):
            raise ValueError("SOMA hand side must be left or right")
        key = (hand_side, device)
        with self._lock:
            # An explicit directory is authoritative, even if incomplete or corrupt.
            if self._root is None:
                self._root = _soma_runtime().get_assets_dir(revision=SOMA_VERSION)
            signature = self._file_signature(self._root)
            if signature != self._signature:
                self._models.clear()
                for name, expected in _FILE_DIGESTS.items():
                    with (self._root / name).open("rb") as stream:
                        actual = file_digest(stream, "sha256").hexdigest()
                    if actual != expected:
                        raise ValueError(
                            f"{name} SHA-256 mismatch: expected {expected}, got {actual}"
                        )
            if key not in self._models:
                model = _load_soma_hand(self._root, hand_side, device)
                if self._file_signature(self._root) != signature:
                    raise ValueError("SOMA asset files changed while loading")
                self._models[key] = model
                self._signature = signature
            return self._models[key]
