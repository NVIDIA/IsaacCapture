// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "metadata_sink.hpp"

#include <filesystem>
#include <set>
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
    std::set<std::filesystem::path> outputs;
    const auto require_new_output = [&outputs](const std::string& path)
    {
        if (path.empty())
            return;
        if (std::filesystem::exists(path))
            throw std::invalid_argument("Ego output already exists; refusing to overwrite: " + path);
        if (!outputs.insert(std::filesystem::weakly_canonical(std::filesystem::absolute(path))).second)
            throw std::invalid_argument("Ego outputs refer to the same path: " + path);
    };
    for (const auto& stream : streams)
        require_new_output(stream.output_path);
    auto metadata_sink = make_schema_metadata_sink(streams, collection_prefix, plugin_root_id, stop_requested);
    return std::make_unique<FrameSink>(streams, std::move(metadata_sink));
}

} // namespace plugins::ego
