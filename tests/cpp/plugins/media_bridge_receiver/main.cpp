// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <camera/camera_host.hpp>
#include <camera/camera_reader.hpp>
#include <media_transport/transport.hpp>

#include <chrono>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <iostream>
#include <thread>
#include <unistd.h>

namespace plugins::media_bridge
{
core::camera::Backend receiver_backend();
}
namespace camera = core::camera;
namespace mt = core::media_transport;
using namespace std::chrono_literals;

// Generated gray 320x240 Annex-B IDR, with x264's encoder-info SEI removed.
constexpr char fixture[] =
    "\x00\x00\x00\x01\x67\x42\xc0\x0d\xda\x05\x07\xec"
    "\x04\x40\x00\x00\x03\x00\x40\x00"
    "\x00\x0f\x23\xc5\x0a\xa8\x00\x00\x00\x01\x68\xce"
    "\x0f\xc8\x00\x00\x01\x65\x88\x84"
    "\x3a\x26\x28\x0c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c"
    "\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c"
    "\x9c\x9c\x9d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5e\x00\x00\x01\x65\x03\x28\x88\x43\xa2"
    "\x62\x80\xc9\xc9\xc9\xc9\xc9\xc9"
    "\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9"
    "\xc9\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xe0\x00\x00\x01\x65\x01\x92"
    "\x22\x10\xe8\x98\xa0\x32\x72\x72\x72\x72\x72\x72"
    "\x72\x72\x72\x72\x72\x72\x72\x72"
    "\x72\x72\x72\x72\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x78";

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    try
    {
        auto transport = mt::make_transport("tcp");
        std::vector<std::unique_ptr<mt::Publisher>> publishers;
        unsigned port = 0;
        for (unsigned attempt = 0; attempt < 40 && publishers.empty(); ++attempt)
        {
            port = 20000 + (getpid() + attempt) % 30000;
            try
            {
                for (const auto* track : { "head/left", "head/right" })
                    publishers.push_back(transport->publisher(
                        { "tcp-listen://127.0.0.1:" + std::to_string(port) + "/client-camera", {} },
                        { track, 320, 240, 30, 1000000 }));
            }
            catch (const std::exception&)
            {
                publishers.clear();
            }
        }
        if (publishers.size() != 2)
            throw std::runtime_error("Cannot bind test publisher");
        std::exception_ptr failure;
        std::jthread sender(
            [&](std::stop_token stop)
            {
                try
                {
                    for (std::uint64_t sequence = 0; !stop.stop_requested(); ++sequence)
                    {
                        for (auto& publisher : publishers)
                        {
                            publisher->feedback();
                            mt::EncodedFrame frame;
                            frame.data.assign(fixture, std::end(fixture) - 1);
                            frame.sequence = sequence;
                            frame.capture_ns = 123456789;
                            frame.keyframe = true;
                            frame.generation = 1;
                            publisher->publish(std::move(frame));
                        }
                        std::this_thread::sleep_for(10ms);
                    }
                }
                catch (...)
                {
                    failure = std::current_exception();
                }
            });
        camera::CameraConfig config;
        config.id = "remote-head";
        config.backend = "media-bridge";
        config.options = { { "transport", "tcp" },
                           { "url", "tcp://127.0.0.1:" + std::to_string(port) + "/receiver" },
                           { "tracks", "head/left,head/right" } };
        auto backend = plugins::media_bridge::receiver_backend();
        auto opened = backend.open(std::span(&config, 1));
        if (!opened[0].source)
            throw std::runtime_error(opened[0].absent);
        const auto path = "/tmp/media-receiver-test-" + std::to_string(getpid()) + ".sock";
        camera::CameraHost host(path);
        host.add_camera(std::move(opened[0].source));
        host.start();
        auto reader = camera::CameraReader::open("remote-head", {}, { path, {} });
        auto held = reader.next(2s);
        if (!held || held->image_count() != 2)
            throw std::runtime_error("No paired frame through CameraReader");
        for (unsigned i = 0; i < 2; ++i)
        {
            const auto view = held->image(i);
            const auto expected = i ? "remote-head/right" : "remote-head/left";
            if (view.stream->id != expected || view.info.device_time_ns != 123456789 ||
                view.info.device_frame_id != held->image(0).info.device_frame_id)
                throw std::runtime_error("Remote identity/timestamp/pairing mismatch");
            unsigned char value = 0;
            if (cudaMemcpy(&value, reinterpret_cast<void*>(view.cuda_plane(0)), 1, cudaMemcpyDeviceToHost) != cudaSuccess ||
                value < 120 || value > 135)
                throw std::runtime_error("Decoded camera pixel mismatch");
        }
        std::this_thread::sleep_for(200ms);
        host.stop();
        unsigned char value = 0;
        if (cudaMemcpy(&value, reinterpret_cast<void*>(held->image(0).cuda_plane(0)), 1, cudaMemcpyDeviceToHost) !=
            cudaSuccess)
            throw std::runtime_error("Held camera slot invalidated at decoder shutdown");
        held.reset();
        sender.request_stop();
        sender.join();
        if (failure)
            std::rethrow_exception(failure);
        std::cout << "TCP decode into CameraHost slots and CameraReader retention passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
