# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import shlex
import subprocess

import pytest

from test_stereo import repo_root


@pytest.mark.skipif(
    os.environ.get("MEDIA_BRIDGE_GPU_TEST") != "1",
    reason="requires NVIDIA GPU, CUDA toolkit, and an X11 display",
)
def test_gpu_display_and_ipc_disconnect(tmp_path):
    root = repo_root()
    source = tmp_path / "gpu_test.cpp"
    source.write_text(
        f'#include "{root}/examples/media_bridge/receiver/gpu_display.cpp"\n'
        + r"""
#include <cuda_runtime_api.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <cassert>
#include <fstream>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--gpu-viewer")
        return GpuDisplay::child(std::stoi(argv[2]), std::stoul(argv[3]));
    using Frame = isaaccapture::media_transport::DecodedFrame;
    Frame frame;
    frame.memory = Frame::Memory::CudaNv12;
    frame.width = frame.height = 64; frame.pitch = 64; frame.byte_size = 64*64*3/2;
    std::vector<unsigned char> bytes(frame.byte_size, 128);
    void* device = nullptr;
    assert(cudaMalloc(&device, bytes.size()) == cudaSuccess);
    frame.pixels = {static_cast<const unsigned char*>(device), [](const unsigned char* p) {
        cudaFree(const_cast<unsigned char*>(p));
    }};
    assert(cudaMemcpy(device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    {
        Window window(1);
        window.upload(0,frame); window.present();
        glReadBuffer(GL_FRONT);
        unsigned char rgba[4]{};
        glReadPixels(320,240,1,1,GL_RGBA,GL_UNSIGNED_BYTE,rgba);
        for (int i=0;i<3;++i) assert(rgba[i]>=125 && rgba[i]<=135);
        // Limited-range BT.601 red exercises UV ordering and the color matrix.
        std::fill(bytes.begin(),bytes.begin()+64*64,81);
        for (std::size_t i=64*64;i<bytes.size();i+=2) {bytes[i]=90;bytes[i+1]=240;}
        assert(cudaMemcpy(device,bytes.data(),bytes.size(),cudaMemcpyHostToDevice)==cudaSuccess);
        frame.bt709=false;
        window.upload(0,frame);window.present();glReadBuffer(GL_FRONT);
        glReadPixels(320,240,1,1,GL_RGBA,GL_UNSIGNED_BYTE,rgba);
        assert(rgba[0]>=245 && rgba[1]<10 && rgba[2]<10);
    }
    for (bool ipc : {false, true}) {
        GpuDisplay display({"left", "right"}, ipc);
        for (int i=0;i<8;++i) {
            display.upload(0, frame); display.upload(1, frame);
            assert(display.present() > 0);
        }
        display.report_title("GPU lifetime test");
        auto bad = frame; bad.pitch = 1;
        if (!ipc) {
            bool rejected = false;
            try { display.upload(0, bad); } catch (...) { rejected=true; }
            assert(rejected);
        } else {
            std::ifstream children("/proc/self/task/"+std::to_string(getpid())+"/children");
            pid_t child=0; children >> child;
            assert(child>0); assert(kill(child,SIGKILL)==0);
            bool rejected = false;
            try { display.upload(0,frame); } catch (...) { rejected=true; }
            assert(rejected);
            // The exporter must reap the viewer before a failed request releases its lease.
            assert(waitpid(child,nullptr,WNOHANG)==-1 && errno==ECHILD);
        }
    }
}
"""
    )
    flags = shlex.split(
        subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "sdl2", "glew"], text=True
        )
    )
    binary = tmp_path / "gpu-test"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-I/usr/local/cuda/include",
            "-I" + str(root / "src/core/media_transport/cpp/inc"),
            str(source),
            "-L/usr/local/cuda/lib64",
            "-Wl,-rpath,/usr/local/cuda/lib64",
            "-lcudart",
            *flags,
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
