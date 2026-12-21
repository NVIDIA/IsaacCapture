// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <schema/tactile_layout_metadata_generated.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace core
{

inline void verify_soma_mesh(const SomaMesh& asset)
{
    if (asset.version()->size() == 0)
    {
        throw std::runtime_error("SomaMesh.version: expected a nonempty SOMA-X release tag");
    }
    if (asset.lod() != SomaLod_MID && asset.lod() != SomaLod_LOW && asset.lod() != SomaLod_XLO)
    {
        throw std::runtime_error("SomaMesh.lod: expected MID, LOW or XLO");
    }
    if (asset.hand_side() != SomaHandSide_LEFT && asset.hand_side() != SomaHandSide_RIGHT)
    {
        throw std::runtime_error("SomaMesh.hand_side: expected LEFT or RIGHT");
    }
}

inline void verify_tactile_mesh_layout(const MeshTactileLayout& layout)
{
    const auto* asset = layout.asset_as_SomaMesh();
    if (asset == nullptr)
    {
        throw std::runtime_error("MeshTactileLayout.asset: expected a SOMA mesh");
    }
    verify_soma_mesh(*asset);
    const auto& taxels = *layout.taxels();
    if (taxels.size() == 0)
    {
        throw std::runtime_error("MeshTactileLayout.taxels: expected at least one taxel");
    }
    for (flatbuffers::uoffset_t i = 0; i < taxels.size(); ++i)
    {
        const auto* taxel = taxels.Get(i);
        const auto* binding = taxel->binding();
        const auto* uv = binding->barycentric_uv();
        const double u = uv->Get(0), v = uv->Get(1);
        if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 || u + v > 1.0 + 1e-6)
        {
            throw std::runtime_error(
                "MeshTactileLayout.taxels[" + std::to_string(i) +
                "].binding.barycentric_uv: expected finite, nonnegative weights with sum at most one");
        }

        const auto* tangent = binding->tangent_coefficients();
        const double a = tangent->Get(0), b = tangent->Get(1);
        if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a * a + b * b - 1.0) > 1e-4)
        {
            throw std::runtime_error("MeshTactileLayout.taxels[" + std::to_string(i) +
                                     "].binding.tangent_coefficients: expected a finite unit coefficient pair");
        }

        const auto* rectangle = taxel->footprint_as_RectangleFootprint();
        if (rectangle == nullptr || !std::isfinite(rectangle->width_m()) || rectangle->width_m() <= 0.0f ||
            !std::isfinite(rectangle->height_m()) || rectangle->height_m() <= 0.0f)
        {
            throw std::runtime_error("MeshTactileLayout.taxels[" + std::to_string(i) +
                                     "].footprint: expected a rectangle with finite, positive dimensions");
        }
    }
}

//! Checks a complete snapshot after FlatBuffers verification.
inline void verify_tactile_layout_metadata(const TactileLayoutMetadata& metadata)
{
    const auto* mesh = metadata.mesh();
    if (mesh == nullptr)
    {
        throw std::runtime_error("TactileLayoutMetadata.mesh: expected a mesh binding");
    }
    verify_tactile_mesh_layout(*mesh);
}

//! Row count of an already verified layout snapshot.
inline flatbuffers::uoffset_t tactile_taxel_count(const TactileLayoutMetadata& metadata)
{
    return metadata.mesh()->taxels()->size();
}

} // namespace core
