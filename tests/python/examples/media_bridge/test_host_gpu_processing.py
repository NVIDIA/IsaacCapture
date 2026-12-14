# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import shlex
import subprocess

import pytest

from test_stereo import repo_root


@pytest.mark.skipif(
    os.environ.get("MEDIA_BRIDGE_GPU_TEST") != "1", reason="requires CUDA GPU and X11"
)
def test_host_processing_pixels_leases_and_viewers(tmp_path):
    root = repo_root()
    source = tmp_path / "processing.cpp"
    source.write_text(
        '#include "gpu_processor.hpp"\n#include "gpu_display.hpp"\n'
        + r"""
#include <remap_table/remap_table.hpp>
#include <cuda_runtime_api.h>
#include <cassert>
#include <fstream>
#include <vector>
#include <stdexcept>
using Frame = isaaccapture::media_transport::DecodedFrame;
void check(cudaError_t status) { assert(status == cudaSuccess); }
int main(int argc, char** argv) {
    if(argc == 4 && std::string(argv[1]) == "--gpu-viewer")
        return GpuDisplay::child(std::stoi(argv[2]), std::stoul(argv[3]));
    Frame source;
    source.width=64; source.height=32; source.memory=Frame::Memory::CudaNv12;
    source.pitch=128; source.byte_size=128*48;
    source.frame_id=123; source.sender_timestamp_us=456;
    source.full_range=true; source.bt709=true;
    source.consumer_take_ns=789; source.decode_ready_ns=700;
    unsigned char* ptr=nullptr; check(cudaMalloc(reinterpret_cast<void**>(&ptr),source.byte_size));
    source.pixels={ptr, [](const unsigned char* p){cudaFree(const_cast<unsigned char*>(p));}};
    std::vector<unsigned char> bytes(source.byte_size,128);
    for(int y=0;y<32;++y) for(int x=0;x<64;++x) bytes[y*128+x]=x*2;
    check(cudaMemcpy(ptr,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
    Frame retained;
    {
        GpuProcessor processor({"box-downscale=2"});
        retained=processor.process(source);
        assert(retained.width==32 && retained.height==16);
        assert(retained.frame_id==123 && retained.sender_timestamp_us==456);
        assert(retained.consumer_take_ns==789 && retained.decode_ready_ns==700);
        assert(retained.full_range && retained.bt709 && retained.memory==source.memory);
        unsigned char pixel=0; check(cudaMemcpy(&pixel,retained.pixels.get(),1,cudaMemcpyDeviceToHost));
        assert(pixel==1);
        check(cudaMemset(ptr,200,source.byte_size));
        for(int i=0;i<20;++i) { auto next=processor.process(source); assert(next.pixels!=retained.pixels); }
        check(cudaMemcpy(&pixel,retained.pixels.get(),1,cudaMemcpyDeviceToHost)); assert(pixel==1);
        auto invalid=source; invalid.width=-2;
        bool rejected=false; try {processor.process(invalid);} catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
        std::vector<Frame> held;
        bool bounded=false;
        try { for(int i=0;i<9;++i) held.push_back(processor.process(source)); }
        catch(const std::runtime_error&){bounded=true;} assert(bounded);
    }
    unsigned char pixel=0; check(cudaMemcpy(&pixel,retained.pixels.get(),1,cudaMemcpyDeviceToHost)); assert(pixel==1);
    // A translation map exercises rectification and ordering against known pixels.
    check(cudaMemcpy(ptr,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
    std::vector<camera_bridge::RemapEntry> entries;
    for(int y=0;y<16;++y) for(int x=0;x<32;++x) entries.push_back({float(x+4),float(y+2)});
    auto table=camera_bridge::encode_remap_table({64,32},{32,16},entries);
    const std::string path=std::string(argv[1])+"/remap.bin";
    std::ofstream file(path,std::ios::binary); file.write(reinterpret_cast<const char*>(table.data()),table.size());file.close();
    GpuProcessor rectify({"rectify="+path,"box-downscale=2"});
    auto transformed=rectify.process(source);
    assert(transformed.width==16 && transformed.height==8);
    check(cudaMemcpy(&pixel,transformed.pixels.get(),1,cudaMemcpyDeviceToHost));assert(pixel==9);
    for(bool ipc : {false,true}) {
        GpuDisplay display({"left","right"},ipc);
        for(int i=0;i<4;++i) {display.upload(0,transformed);display.upload(1,retained);assert(display.present()>0);}
    }
}
"""
    )
    flags = shlex.split(
        subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "sdl2", "glew"], text=True
        )
    )
    binary = tmp_path / "processing"
    receiver = root / "examples/media_bridge/receiver"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-I" + str(receiver),
            "-I/usr/local/cuda/include",
            "-I" + str(root / "src/core/media_transport/cpp/inc"),
            "-I" + str(root / "examples/camera_livekit_bridge/gpu_ops/inc"),
            "-I" + str(root / "examples/camera_livekit_bridge/remap_table/inc"),
            str(source),
            str(receiver / "gpu_processor.cpp"),
            str(receiver / "gpu_display.cpp"),
            os.environ["MEDIA_BRIDGE_GPU_OPS_TEST"],
            os.environ["MEDIA_BRIDGE_REMAP_TEST"],
            "-L/usr/local/cuda/lib64",
            "-Wl,-rpath,/usr/local/cuda/lib64",
            "-lcudart",
            *flags,
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary), str(tmp_path)], check=True, timeout=30)


def test_shared_step_selection(tmp_path):
    root = repo_root()
    source = tmp_path / "step_selection.cpp"
    source.write_text(r"""
#include <gpu_ops/gpu_step_spec.hpp>
#include <cassert>
using namespace camera_bridge;
int main() {
    auto left = parse_gpu_step_option("head/left:rectify=/tmp/map:a=b");
    assert(left && left->stream == "head/left" && left->spec == "rectify=/tmp/map:a=b");
    assert(!parse_gpu_step_option(":rectify=x"));
    assert(!parse_gpu_step_option("head/left:"));
    std::vector<GpuStepOption> options{*left, *parse_gpu_step_option("box-downscale=2")};
    const std::vector<std::string> tracks{"head/left", "head/right"};
    assert(!gpu_step_for_unknown_stream(options, tracks));
    assert(!gpu_step_shared_between_cameras(options, tracks.size()));
    assert(gpu_steps_for_stream(options, "head/left").size() == 2);
    assert(gpu_steps_for_stream(options, "head/right").size() == 1);
    options.push_back(*parse_gpu_step_option("rectify=/tmp/right"));
    assert(gpu_step_shared_between_cameras(options, 2));
    assert(!gpu_step_shared_between_cameras(options, 1));
    options.push_back(*parse_gpu_step_option("missing:box-downscale=2"));
    assert(gpu_step_for_unknown_stream(options, tracks)->stream == "missing");
}
""")
    binary = tmp_path / "step_selection"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I" + str(root / "examples/camera_livekit_bridge/gpu_ops/inc"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
