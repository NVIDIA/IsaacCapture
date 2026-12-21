// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tactile_layout_metadata_validation.hpp"
#include "tactile_metadata_validation.hpp"

#include <schema/tactile_array_generated.h>

#include <stdexcept>
#include <string>
#include <string_view>

namespace core
{

template <typename MetadataT>
inline const char* metadata_file_identifier()
{
    return nullptr;
}

template <>
inline const char* metadata_file_identifier<TactileLayoutMetadata>()
{
    return TactileLayoutMetadataIdentifier();
}

//! Throws on invalid semantics after FlatBuffers verification; schemas without extra rules are a no-op.
template <typename MetadataT>
inline void verify_metadata(const MetadataT&)
{
}

template <>
inline void verify_metadata<TactileMetadata>(const TactileMetadata& metadata)
{
    verify_tactile_metadata(metadata);
}

template <>
inline void verify_metadata<TactileLayoutMetadata>(const TactileLayoutMetadata& metadata)
{
    verify_tactile_layout_metadata(metadata);
}

//! Keep stream context here so live and replay report the same diagnostic.
template <typename MetadataT>
inline void verify_metadata(const MetadataT& metadata, std::string_view name)
{
    try
    {
        verify_metadata(metadata);
    }
    catch (const std::runtime_error& error)
    {
        throw std::runtime_error(std::string(name) + ": " + error.what());
    }
}

template <typename MetadataT, typename FrameT>
inline void verify_frame_against_metadata(const MetadataT&, const FrameT&, std::string_view)
{
}

inline void verify_tactile_force_count(const TactileDataArray& frame,
                                       flatbuffers::uoffset_t taxel_count,
                                       std::string_view stream_name)
{
    const auto force_count = frame.taxel_forces()->size();
    if (force_count != taxel_count)
    {
        throw std::runtime_error(std::string(stream_name) + ": tactile frame force count is " +
                                 std::to_string(force_count) + ", metadata taxel count is " +
                                 std::to_string(taxel_count));
    }
}

inline void verify_frame_against_metadata(const TactileMetadata& metadata,
                                          const TactileDataArray& frame,
                                          std::string_view stream_name)
{
    verify_tactile_force_count(frame, metadata.geometry_mapping_as_LBS()->taxel_bind_poses()->size(), stream_name);
}

inline void verify_frame_against_metadata(const TactileLayoutMetadata& metadata,
                                          const TactileDataArray& frame,
                                          std::string_view stream_name)
{
    verify_tactile_force_count(frame, tactile_taxel_count(metadata), stream_name);
}

} // namespace core
