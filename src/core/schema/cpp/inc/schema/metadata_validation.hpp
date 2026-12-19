// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tactile_layout_metadata_validation.hpp"
#include "tactile_metadata_validation.hpp"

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

} // namespace core
