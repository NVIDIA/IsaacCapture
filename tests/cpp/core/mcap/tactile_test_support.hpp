// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <schema/serialized.hpp>
#include <schema/tactile_layout_metadata_generated.h>
#include <schema/tactile_metadata_generated.h>

#include <array>
#include <cstdint>
#include <memory>
#include <utility>

namespace mcap_test
{

inline core::Serialized<core::TactileMetadata> make_tactile_metadata()
{
    core::HandSkeletonRefT segment_source;
    segment_source.joint_ids = { core::HandJoint_WRIST };
    core::LBST lbs;
    lbs.segment_bind_poses.emplace_back(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1));
    lbs.taxel_bind_poses.assign(2, lbs.segment_bind_poses.front());
    lbs.taxel_segment_indices.resize(2);
    const std::array<float, 4> weights = { 1, 0, 0, 0 };
    lbs.taxel_segment_weights.assign(2, core::Float4(flatbuffers::span<const float, 4>(weights.data(), 4)));
    core::TactileMetadataT native;
    native.geometry_mapping.Set(std::move(lbs));
    native.segment_source.Set(std::move(segment_source));
    return core::pack<core::TactileMetadata>(native);
}

inline core::TactileLayoutMetadataT make_tactile_layout()
{
    core::SomaMeshT asset;
    asset.version = "v0.3.1";
    asset.lod = core::SomaLod_MID;
    asset.hand_side = core::SomaHandSide_RIGHT;
    const std::array<uint8_t, 32> geometry = { 42 };
    asset.geometry_sha256 = std::make_shared<core::Sha256Digest>(flatbuffers::span<const uint8_t, 32>(geometry));

    core::TactileLayoutMetadataT metadata;
    metadata.mesh = std::make_shared<core::MeshTactileLayoutT>();
    auto& layout = *metadata.mesh;
    const std::array<float, 2> uv = { 0.25f, 0.5f };
    const std::array<float, 2> tangent = { 0.0f, 1.0f };
    for (uint32_t row : { 42u, 7u })
    {
        auto taxel = std::make_shared<core::MeshTaxelT>();
        taxel->binding = std::make_shared<core::BarycentricBinding>(
            row, flatbuffers::span<const float, 2>(uv), flatbuffers::span<const float, 2>(tangent));
        core::RectangleFootprintT rectangle;
        rectangle.width_m = row == 42 ? 0.004f : 0.006f;
        rectangle.height_m = 0.002f;
        taxel->footprint.Set(std::move(rectangle));
        layout.taxels.push_back(std::move(taxel));
    }

    layout.asset.Set(std::move(asset));
    return metadata;
}

} // namespace mcap_test
