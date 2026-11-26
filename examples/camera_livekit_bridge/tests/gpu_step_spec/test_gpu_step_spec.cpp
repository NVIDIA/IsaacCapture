// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// `--gpu-step [STREAM:]NAME[=ARGS]`: how a value is split and which steps each stream gets.

#include <gpu_ops/gpu_step_spec.hpp>

#include <iostream>
#include <string>
#include <vector>

namespace
{

using camera_bridge::GpuStepOption;
using camera_bridge::parse_gpu_step_option;

int g_failures = 0;

void check(bool condition, const std::string& what)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << what << "\n";
        ++g_failures;
    }
}

// True when `text` splits into this stream (empty: every stream) and this step spec.
bool splits(const std::string& text, const std::string& stream, const std::string& spec)
{
    const auto option = parse_gpu_step_option(text);
    return option.has_value() && option->stream == stream && option->spec == spec;
}

GpuStepOption option(const std::string& text)
{
    return parse_gpu_step_option(text).value_or(GpuStepOption{});
}

} // namespace

int main()
{
    // Without a stream the value is the step spec, for every stream.
    check(splits("sine-warp", "", "sine-warp"), "a bare name");
    check(splits("sine-warp=14,90", "", "sine-warp=14,90"), "a name with arguments");
    check(splits("rectify=/data/head.icrmap", "", "rectify=/data/head.icrmap"), "a path argument");

    // With a stream.
    check(splits("head:sine-warp", "head", "sine-warp"), "a stream and a bare name");
    check(splits("head:rectify=/data/head.icrmap", "head", "rectify=/data/head.icrmap"), "a stream and a path");
    check(splits("wrist1:sine-warp=4,32,0.5", "wrist1", "sine-warp=4,32,0.5"), "a stream and a number list");

    // Only a colon before the first `=` separates a stream: everything after that `=` belongs to the step.
    check(splits("rectify=/mnt/a:b/head.icrmap", "", "rectify=/mnt/a:b/head.icrmap"), "a path with a colon");
    check(splits("rectify=/mnt/a=b,c:d/head.icrmap", "", "rectify=/mnt/a=b,c:d/head.icrmap"),
          "a path with equals signs, commas and colons");
    check(splits("head:rectify=/mnt/a:b/x=1,y=2.icrmap", "head", "rectify=/mnt/a:b/x=1,y=2.icrmap"),
          "a stream and a path with colons, equals signs and commas");
    check(splits("rectify=head:left.icrmap", "", "rectify=head:left.icrmap"), "a colon only after the equals sign");
    check(splits("rectify=", "", "rectify="), "an empty argument is the step's to refuse");

    // A stream name may hold a colon: the last one before the `=` separates.
    check(splits("rig:head:rectify=/t.icrmap", "rig:head", "rectify=/t.icrmap"), "a stream name with a colon");

    // No stream or no step name.
    check(!parse_gpu_step_option("").has_value(), "an empty value is refused");
    check(!parse_gpu_step_option("=14,90").has_value(), "arguments without a name are refused");
    check(!parse_gpu_step_option(":rectify=/t.icrmap").has_value(), "an empty stream is refused");
    check(!parse_gpu_step_option("head:").has_value(), "a stream without a step is refused");
    check(!parse_gpu_step_option("head:=/t.icrmap").has_value(), "a stream and arguments without a name are refused");

    // Each stream gets the steps for every stream and its own, in the order given.
    const std::vector<GpuStepOption> options = {
        option("head:rectify=/t/head.icrmap"),
        option("sine-warp=2"),
        option("wrist1:rectify=/t/w1.icrmap"),
        option("head:sine-warp=4"),
        option("wrist1:sine-warp"),
        option("sine-warp=8"),
    };
    using Specs = std::vector<std::string>;
    check(camera_bridge::gpu_steps_for_stream(options, "head") ==
              Specs{ "rectify=/t/head.icrmap", "sine-warp=2", "sine-warp=4", "sine-warp=8" },
          "head gets its steps and the shared ones in order");
    check(camera_bridge::gpu_steps_for_stream(options, "wrist1") ==
              Specs{ "sine-warp=2", "rectify=/t/w1.icrmap", "sine-warp", "sine-warp=8" },
          "wrist1 gets its steps and the shared ones in order");
    check(camera_bridge::gpu_steps_for_stream(options, "wrist2") == Specs{ "sine-warp=2", "sine-warp=8" },
          "a stream with no step of its own gets the shared ones");
    check(camera_bridge::gpu_steps_for_stream({}, "head").empty(), "no options, no steps");

    // A step for a stream that is not published is found; the first such one is reported.
    const Specs published = { "head", "wrist1" };
    check(camera_bridge::gpu_step_for_unknown_stream(options, published) == nullptr, "every named stream is published");
    check(camera_bridge::gpu_step_for_unknown_stream({ option("sine-warp") }, {}) == nullptr,
          "a step for every stream names none");
    const std::vector<GpuStepOption> stray = { option("head:sine-warp"), option("wrist2:rectify=/t/w2.icrmap"),
                                               option("chest:sine-warp") };
    const GpuStepOption* unknown = camera_bridge::gpu_step_for_unknown_stream(stray, published);
    check(unknown != nullptr && unknown->stream == "wrist2" && unknown->spec == "rectify=/t/w2.icrmap",
          "a step for an unpublished stream is found");
    // Stream names are compared whole and case matters.
    check(camera_bridge::gpu_step_for_unknown_stream({ option("Head:sine-warp") }, published) != nullptr,
          "a stream name differing in case is unknown");
    check(camera_bridge::gpu_step_for_unknown_stream({ option("hea:sine-warp") }, published) != nullptr,
          "a prefix of a stream name is unknown");

    if (g_failures != 0)
    {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "gpu_step_spec: all checks passed\n";
    return 0;
}
