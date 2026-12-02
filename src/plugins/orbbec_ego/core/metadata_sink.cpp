// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "metadata_sink.hpp"

#include "frame_sink.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace plugins::ego
{

std::unique_ptr<FrameSink> create_frame_sink(const std::vector<StreamConfig>& streams,
                                             const std::string& collection_prefix,
                                             const std::string& plugin_root_id,
                                             const std::function<bool()>& stop_requested)
{
    if (collection_prefix.empty())
        throw std::invalid_argument("--collection-prefix is required for capture");
    detail::validate_frame_outputs(streams);
    auto metadata_sink = make_schema_metadata_sink(streams, collection_prefix, plugin_root_id, stop_requested);
    return std::make_unique<FrameSink>(streams, std::move(metadata_sink));
}

} // namespace plugins::ego
