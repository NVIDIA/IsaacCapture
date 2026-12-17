# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned SOMA-X hand assets and a prepared upstream layer."""

from __future__ import annotations

from collections.abc import Mapping
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

_RUNTIME_VERSION = "0.3.1"
_REFERENCE_POSE_ID = "t_pose_world__v0.2.0"
_FILE_DIGESTS = {
    "SOMAHand.npz": "233e9225c1da05c6a3dd98107b9f027f2366e3b972bbe67e0d164e5d28619fff",
    "SOMA_neutral.npz": "5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63",
    "SOMA_template_rig.usda": "a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856",
    "SOMA_procedural_transforms.json": "9853e19ab51625ffaa7d9e7ccf0e443272c2740837604e6bacd66604e8edf509",
}
_TOPOLOGY_DIGESTS = {
    "left": "132df026bd71442684b995f1b2c06c9654ffbf2cda52e188438701a19489deb2",
    "right": "5eaee02dd7866431ddecfae420f49074cd45ea1bffda86644ba01a71f4d182f2",
}


def _soma_hand_spec(hand_side: str) -> dict[str, Any]:
    if hand_side not in _TOPOLOGY_DIGESTS:
        raise ValueError("SOMA hand side must be left or right")
    return {
        "version": 1,
        "backend": "soma-hand",
        "runtime": f"py-soma-x=={_RUNTIME_VERSION}",
        "asset_repository": "nvidia/SOMA-X",
        "asset_revision": "104578ed58857f6faa7592fb83d0a2dad43c36fa",
        "hand_side": hand_side,
        "lod": "mid",
        "identity_model_type": "soma",
        "identity": "neutral",
        "skinning_mode": "torch",
        "global_scale": 1.0,
        "repose_to_bind_pose": False,
        "reference_pose_id": _REFERENCE_POSE_ID,
        "vertex_frame": "right-handed wrist-local meters",
        "face_winding": "outward",
        "apply_correctives": False,
        "files": dict(_FILE_DIGESTS),
    }


def soma_hand_manifest(hand_side: str) -> bytes:
    """Return the exact UTF-8 bytes used to identify the built-in manifest."""
    return json.dumps(
        _soma_hand_spec(hand_side), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def soma_hand_topology_sha256(hand_side: str) -> bytes:
    if hand_side not in _TOPOLOGY_DIGESTS:
        raise ValueError("SOMA hand side must be left or right")
    return bytes.fromhex(_TOPOLOGY_DIGESTS[hand_side])


class SomaHandModel:
    """Prepared neutral hand with an immutable reference mesh and a posed-mesh API."""

    def __init__(self, layer: Any, reference_pose: Any) -> None:
        self._layer = layer
        self._reference_pose = reference_pose
        self._lock = Lock()
        faces = layer.faces.detach().cpu().numpy()
        self._faces = np.frombuffer(faces.tobytes(), dtype=faces.dtype).reshape(
            faces.shape
        )
        reference = self.pose_vertices(np.tile(np.eye(3, dtype=np.float32), (25, 1, 1)))
        self._reference_vertices_m = np.frombuffer(
            reference.tobytes(), dtype=reference.dtype
        ).reshape(reference.shape)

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


def load_soma_hand(
    asset_root: Path, manifest: Mapping[str, Any], device: str
) -> SomaHandModel:
    """Load the SOMA hand after the resolver has verified the local asset files."""
    side = manifest.get("hand_side")
    if side not in ("left", "right") or manifest != _soma_hand_spec(side):
        raise ValueError("unsupported SOMA hand manifest")
    requirement = f"py-soma-x=={_RUNTIME_VERSION}"
    try:
        installed_version = version("py-soma-x")
    except PackageNotFoundError as exc:
        raise ImportError(f"SOMA mesh resolution requires {requirement}") from exc
    if installed_version != _RUNTIME_VERSION:
        raise ImportError(
            f"SOMA mesh resolution requires {requirement}; found {installed_version}"
        )

    import soma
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
        raise ValueError("loaded SOMA hand layer disagrees with the manifest")
    reference_pose = layer.get_reference_pose(reference_id=_REFERENCE_POSE_ID)
    with torch.no_grad():
        layer.prepare_identity(
            torch.zeros((1, layer.identity_model.num_identity_coeffs), device=device),
            repose_to_bind_pose=False,
            global_scale=1.0,
        )
    return SomaHandModel(layer, reference_pose)
