# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve typed tactile mesh references and validate their taxel anchors."""

from pathlib import Path

import numpy as np

from isaaccapture.schema import MeshTactileLayout, SomaHandSide, SomaLod, SomaMesh
from isaaccapture.soma import (
    SOMA_HAND_SHA256,
    SOMA_VERSION,
    SomaHandLoader,
    SomaHandModel,
)

from .mesh_binding import valid_triangles


class MeshAssetError(ValueError):
    """The mesh reference or binding disagrees with the requested asset."""


def soma_hand_asset_ref(hand_side: str, *, lod: SomaLod = SomaLod.MID) -> SomaMesh:
    """Build a reference to a supported hand without loading SOMA-X."""
    if hand_side not in ("left", "right"):
        raise MeshAssetError("SOMA hand side must be left or right")
    if not isinstance(lod, SomaLod) or lod == SomaLod.UNSPECIFIED:
        raise MeshAssetError("Specify a SOMA hand LOD")
    return SomaMesh(
        SOMA_VERSION,
        lod,
        SomaHandSide.LEFT if hand_side == "left" else SomaHandSide.RIGHT,
        SOMA_HAND_SHA256,
    )


class MeshAssetResolver:
    """Use a local directory or let SOMA-X fetch the pinned assets on first use."""

    def __init__(
        self, asset_root: str | Path | None = None, *, global_scale: float = 1.0
    ) -> None:
        self._soma = SomaHandLoader(asset_root)
        self._global_scale = global_scale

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
        side = ref.hand_side.name.lower()
        if expected_side is not None and expected_side != side:
            raise MeshAssetError(f"expected hand side {expected_side!r}, got {side!r}")
        if ref.geometry_sha256 != SOMA_HAND_SHA256:
            raise MeshAssetError(
                f"SOMAHand.npz SHA-256 mismatch: expected {SOMA_HAND_SHA256.hex()}, got {ref.geometry_sha256.hex()}"
            )
        try:
            return self._soma.load(
                side,
                lod=ref.lod.name.lower(),
                device=device,
                global_scale=self._global_scale,
            )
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
        indices = np.fromiter(
            (t.binding.triangle_index for t in layout.taxels), np.uint32
        )
        outside = np.flatnonzero(indices >= len(model.faces))
        if outside.size:
            row = outside[0]
            raise MeshAssetError(
                f"taxel {row}: triangle index {indices[row]} is outside {len(model.faces)} faces"
            )
        triangles = model.reference_vertices_m[model.faces[indices]]
        degenerate = np.flatnonzero(~valid_triangles(triangles))
        if degenerate.size:
            row = degenerate[0]
            raise MeshAssetError(
                f"taxel {row}: reference triangle {indices[row]} is degenerate"
            )
        return model
