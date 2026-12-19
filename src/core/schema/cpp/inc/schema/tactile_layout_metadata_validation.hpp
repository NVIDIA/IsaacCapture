// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <schema/tactile_layout_metadata_generated.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

namespace core
{

inline void verify_tactile_mesh_layout(const MeshBarycentric& mesh, const MeshAssetRef& asset)
{
    if (const auto* uri = asset.model_manifest_uri(); uri != nullptr && uri->size() == 0)
    {
        throw std::runtime_error("MeshAssetRef.model_manifest_uri: expected a nonempty URI when present");
    }

    const auto count = mesh.taxels()->size();
    if (count == 0 || mesh.footprints()->size() != count)
    {
        throw std::runtime_error("MeshBarycentric.footprints: expected one footprint per taxel in a nonempty layout");
    }
    for (flatbuffers::uoffset_t i = 0; i < count; ++i)
    {
        const auto* taxel = mesh.taxels()->Get(i);
        const auto* uv = taxel->barycentric_uv();
        const double u = uv->Get(0), v = uv->Get(1);
        if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 || u + v > 1.0 + 1e-6)
        {
            throw std::runtime_error("MeshBarycentric.barycentric_uv[" + std::to_string(i) +
                                     "]: expected finite, nonnegative weights with sum at most one");
        }

        const auto* tangent = taxel->tangent_coefficients();
        const double a = tangent->Get(0), b = tangent->Get(1);
        if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a * a + b * b - 1.0) > 1e-4)
        {
            throw std::runtime_error("MeshBarycentric.tangent_coefficients[" + std::to_string(i) +
                                     "]: expected a finite unit coefficient pair");
        }

        const auto* rectangle = mesh.footprints()->Get(i)->shape_as_RectangleFootprint();
        if (rectangle == nullptr || !std::isfinite(rectangle->width_m()) || rectangle->width_m() <= 0.0f ||
            !std::isfinite(rectangle->height_m()) || rectangle->height_m() <= 0.0f)
        {
            throw std::runtime_error("MeshBarycentric.footprints[" + std::to_string(i) +
                                     "]: expected a rectangle with finite, positive dimensions");
        }
    }
}

//! Checks a complete snapshot after FlatBuffers verification.
inline void verify_tactile_layout_metadata(const TactileLayoutMetadata& metadata)
{
    const auto& layouts = *metadata.layouts();
    if (layouts.size() == 0)
    {
        throw std::runtime_error("TactileLayoutMetadata.layouts: expected at least one layout");
    }

    std::unordered_set<std::string_view> ids;
    flatbuffers::uoffset_t taxel_count = 0;
    for (const auto* entry : layouts)
    {
        const std::string_view id = entry->layout_id()->string_view();
        if (id.empty() || !ids.insert(id).second)
        {
            throw std::runtime_error("TactileLayoutMetadata.layout_id: expected nonempty and unique layout IDs");
        }

        const auto* layout = entry->layout_as_MeshTactileLayout();
        if (layout == nullptr)
        {
            throw std::runtime_error("TactileLayoutMetadata: unsupported layout for '" + entry->layout_id()->str() + "'");
        }
        const auto& binding = *layout->binding();
        verify_tactile_mesh_layout(binding, *layout->asset());
        if (taxel_count != 0 && taxel_count != binding.taxels()->size())
        {
            throw std::runtime_error("TactileLayoutMetadata.layouts: all layouts must have the same taxel count");
        }
        taxel_count = binding.taxels()->size();
    }
}

//! Row count of an already verified layout snapshot.
inline flatbuffers::uoffset_t tactile_taxel_count(const TactileLayoutMetadata& metadata)
{
    return metadata.layouts()->Get(0)->layout_as_MeshTactileLayout()->binding()->taxels()->size();
}

} // namespace core
