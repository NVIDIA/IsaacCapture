# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tactile mesh assets and stream limits."""

from isaaccapture.schema import TRACKER_METADATA_MAX_SIZE

from .mesh_asset import MeshAssetError, MeshAssetResolver, soma_hand_asset_ref

# Even a shared MeshTaxel table costs a 4-byte offset per row in TLAY.
# Its corresponding force vector costs 12 bytes in TactileDataArray.
MAX_LAYOUT_FORCE_BYTES = 3 * TRACKER_METADATA_MAX_SIZE

__all__ = [
    "MAX_LAYOUT_FORCE_BYTES",
    "MeshAssetError",
    "MeshAssetResolver",
    "soma_hand_asset_ref",
]
