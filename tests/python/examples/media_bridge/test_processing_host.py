# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import subprocess

from test_stereo import repo_root


def test_processing_options_and_analytic_remap(tmp_path):
    root = repo_root() / "examples/camera_livekit_bridge"
    source = tmp_path / "processing.cpp"
    source.write_text(r"""
#include <gpu_ops/gpu_step_spec.hpp>
#include <remap_table/remap_pixel.hpp>
#include <cassert>
#include <stdexcept>
int main() {
    using namespace camera_bridge;
    auto parsed = parse_gpu_step_option("head/left:rectify=/a:b=c");
    assert(parsed && parsed->stream == "head/left" && parsed->spec == "rectify=/a:b=c");
    assert(!parse_gpu_step_option(":rectify=x"));
    assert(!parse_gpu_step_option("head/left:"));
    std::vector<GpuStepOption> options{*parsed, {"", "box-downscale=2"}};
    assert(gpu_steps_for_stream(options, "head/right") == std::vector<std::string>{"box-downscale=2"});
    assert(gpu_step_for_unknown_stream(options, {"head/right"}) == &options[0]);
    assert(!gpu_step_shared_between_cameras(options, 2));
    options[0].stream.clear();
    assert(gpu_step_shared_between_cameras(options, 2) == &options[0]);
    auto refused = first_refused_gpu_step(options, [](const std::string&){throw std::invalid_argument("bad table");});
    assert(refused && refused->reason == "bad table");
    // Independent analytic oracle: halfway between four samples averages them.
    const uint8_t pixels[] = {0, 20, 40, 60};
    const RemapEntry table[] = {{0.5f, 0.5f}, {-1, 0}};
    uint8_t output[2] = {};
    const RemapPlaneJob job{table, pixels, 2, 2, 2, output, 2, 2, 1, 16};
    remap_luma_pixel(job, 0, 0);
    remap_luma_pixel(job, 1, 0);
    assert(output[0] == 30 && output[1] == 16);
}
""")
    binary = tmp_path / "processing"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-I",
            str(root / "gpu_ops/inc"),
            "-I",
            str(root / "remap_table/inc"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
