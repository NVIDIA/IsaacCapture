// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <exception>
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

/// The option as it was given on the command line, `[STREAM:]NAME[=ARGS]`, for an error that quotes it.
inline std::string gpu_step_option_text(const GpuStepOption& option)
{
    return option.stream.empty() ? option.spec : option.stream + ":" + option.spec;
}

/// True for a step whose argument belongs to one camera, so it must not be shared between streams. `rectify` reads a
/// table made for one camera; the size check alone cannot tell two cameras of one resolution apart.
inline bool gpu_step_is_per_camera(const std::string& spec)
{
    return spec.substr(0, spec.find('=')) == "rectify";
}

/// The first per-camera step given without a stream while `stream_count` streams run, or nullptr. With one stream
/// "every stream" is that stream, so nothing is shared.
inline const GpuStepOption* gpu_step_shared_between_cameras(const std::vector<GpuStepOption>& options,
                                                            std::size_t stream_count)
{
    if (stream_count < 2)
        return nullptr;
    for (const auto& option : options)
    {
        if (option.stream.empty() && gpu_step_is_per_camera(option.spec))
            return &option;
    }
    return nullptr;
}

/// A `--gpu-step` option no step can be made from, and why.
struct GpuStepRefusal
{
    std::string option;
    std::string reason;
};

/// The first option `make(spec)` throws for, with what it said, or nullopt when a step can be made from every one.
/// `make` is make_gpu_step(); it is a parameter so this header stays free of CUDA. Run before anything connects, so a
/// mistyped step name stops the bridge with the flag instead of failing later inside one stream's worker.
template <typename Make>
std::optional<GpuStepRefusal> first_refused_gpu_step(const std::vector<GpuStepOption>& options, Make&& make)
{
    for (const auto& option : options)
    {
        try
        {
            make(option.spec);
        }
        catch (const std::exception& error)
        {
            return GpuStepRefusal{ gpu_step_option_text(option), error.what() };
        }
    }
    return std::nullopt;
}

} // namespace camera_bridge
