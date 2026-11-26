// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace camera_bridge
{

/// One `--gpu-step [STREAM:]NAME[=ARGS]` value. This header includes no CUDA header, so it is tested on the host.
struct GpuStepOption
{
    /// The `--stream` NAME the step is for; empty when it is for every stream.
    std::string stream;
    /// `NAME[=ARGS]`, what make_gpu_step() takes.
    std::string spec;
};

/// Splits a `--gpu-step` value. The stream ends at the last `:` before the first `=`, so ARGS may hold any character
/// (a path with colons and equals signs). Empty when the stream or the step name would be empty.
inline std::optional<GpuStepOption> parse_gpu_step_option(const std::string& text)
{
    const std::string head = text.substr(0, text.find('='));
    const auto colon = head.rfind(':');
    GpuStepOption option;
    if (colon == std::string::npos)
    {
        if (head.empty())
            return std::nullopt;
        option.spec = text;
        return option;
    }
    if (colon == 0 || colon + 1 == head.size())
        return std::nullopt;
    option.stream = text.substr(0, colon);
    option.spec = text.substr(colon + 1);
    return option;
}

/// The specs that run on `stream`, in the order given: those for every stream and those that name it.
inline std::vector<std::string> gpu_steps_for_stream(const std::vector<GpuStepOption>& options, const std::string& stream)
{
    std::vector<std::string> specs;
    for (const auto& option : options)
    {
        if (option.stream.empty() || option.stream == stream)
            specs.push_back(option.spec);
    }
    return specs;
}

/// The first option that names a stream missing from `streams`, or nullptr when every option has a stream to run on.
inline const GpuStepOption* gpu_step_for_unknown_stream(const std::vector<GpuStepOption>& options,
                                                        const std::vector<std::string>& streams)
{
    for (const auto& option : options)
    {
        if (!option.stream.empty() && std::find(streams.begin(), streams.end(), option.stream) == streams.end())
            return &option;
    }
    return nullptr;
}

} // namespace camera_bridge
