# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve typed tactile mesh references and validate their taxel anchors."""

from pathlib import Path

import numpy as np

from isaaccapture.schema import (
    MeshTactileLayout,
    MeshTaxel,
    SomaHandSide,
    SomaLod,
    SomaMesh,
)
from isaaccapture.soma import (
    SOMA_HAND_SHA256,
    SOMA_VERSION,
    SomaHandLoader,
    SomaHandModel,
)


class MeshAssetError(ValueError):
    """The mesh reference or binding disagrees with the requested asset."""


def soma_hand_asset_ref(hand_side: str) -> SomaMesh:
    """Build a reference to the supported mid-LOD hand without loading SOMA-X."""
    if hand_side not in ("left", "right"):
        raise MeshAssetError("SOMA hand side must be left or right")
    return SomaMesh(
        SOMA_VERSION,
        SomaLod.MID,
        SomaHandSide.LEFT if hand_side == "left" else SomaHandSide.RIGHT,
        SOMA_HAND_SHA256,
    )


def _validate_bindings(model: SomaHandModel, taxels: list[MeshTaxel]) -> None:
    indices = np.fromiter(
        (taxel.binding.triangle_index for taxel in taxels),
        dtype=np.uint32,
        count=len(taxels),
    )
    outside = np.flatnonzero(indices >= len(model.faces))
    if len(outside):
        row = outside[0]
        raise MeshAssetError(
            f"taxel {row}: triangle index {indices[row]} is outside {len(model.faces)} faces"
        )
    triangles = model.reference_vertices_m[model.faces[indices]].astype(np.float64)
    edge_x = triangles[:, 1] - triangles[:, 0]
    edge_y = triangles[:, 2] - triangles[:, 0]
    length_x = np.linalg.norm(edge_x, axis=1)
    length_y = np.linalg.norm(edge_y, axis=1)
    area2 = np.linalg.norm(np.cross(edge_x, edge_y), axis=1)
    degenerate = np.flatnonzero(
        (length_x <= 1e-8) | (area2 <= np.maximum(1e-16, 1e-6 * length_x * length_y))
    )
    if len(degenerate):
        row = degenerate[0]
        raise MeshAssetError(
            f"taxel {row}: reference triangle {indices[row]} is degenerate"
        )


class MeshAssetResolver:
    """Use a local directory or let SOMA-X fetch the pinned assets on first use."""

    def __init__(self, asset_root: str | Path | None = None) -> None:
        self._soma = SomaHandLoader(asset_root)

    def resolve(
        self,
        ref: SomaMesh,
        *,
        expected_side: str | None = None,
        device: str = "cpu",
    ) -> SomaHandModel:
        """Check the complete reference on every lookup, including cache hits."""
        if not isinstance(ref, SomaMesh):
            raise MeshAssetError(f"unsupported mesh type: {type(ref).__name__}")
        if ref.version != SOMA_VERSION:
            raise MeshAssetError(
                f"expected SOMA version {SOMA_VERSION}, got {ref.version!r}"
            )
        if ref.lod != SomaLod.MID:
            raise MeshAssetError(f"expected SOMA LOD MID, got {ref.lod.name}")
        side = ref.hand_side.name.lower()
        if expected_side is not None and expected_side != side:
            raise MeshAssetError(f"expected hand side {expected_side!r}, got {side!r}")
        if ref.geometry_sha256 != SOMA_HAND_SHA256:
            raise MeshAssetError(
                f"SOMAHand.npz SHA-256 mismatch: expected {SOMA_HAND_SHA256.hex()}, got {ref.geometry_sha256.hex()}"
            )
        try:
            return self._soma.load(side, device=device)
        except ValueError as error:
            raise MeshAssetError(str(error)) from error

    def resolve_layout(
        self,
        layout: MeshTactileLayout,
        *,
        expected_side: str | None = None,
        device: str = "cpu",
    ) -> SomaHandModel:
        """Resolve the mesh before checking face bounds and reference geometry."""
        model = self.resolve(layout.asset, expected_side=expected_side, device=device)
        _validate_bindings(model, layout.taxels)
        return model
