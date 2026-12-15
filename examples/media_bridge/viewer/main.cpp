// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "gpu_display.hpp"

#include <camera/camera_reader.hpp>
#include <log_bridge/logger.hpp>

#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>

namespace
{
volatile std::sig_atomic_t stopped = 0;

void stop(int)
{
    stopped = 1;
}
}

int main(int argc, char** argv)
{
    if (argc < 2 || argc > 3)
    {
        std::cout << "Usage: media_bridge_camera_viewer GROUP [SECONDS]\n";
        return 2;
    }
    try
    {
        const double seconds = argc == 3 ? std::stod(argv[2]) : 3600;
        if (!std::isfinite(seconds) || seconds <= 0)
        {
            throw std::invalid_argument("SECONDS must be positive");
        }
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        auto reader = core::camera::CameraReader::open(argv[1]);
        GpuDisplay display(reader.group().streams.size());
        auto log = isaaccapture::Logger::get("isaaccapture.examples.media_bridge.viewer");
        const auto start = std::chrono::steady_clock::now();
        auto report = start;
        std::uint64_t count = 0, previous = 0, skipped = 0;
        double handoff_ms = 0;
        std::uint64_t timed = 0;
        while (!stopped && !display.closed() &&
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds)
        {
            auto frame = reader.next(std::chrono::milliseconds(100));
            if (!frame)
            {
                continue;
            }
            const auto taken = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < frame->image_count(); ++i)
            {
                display.upload(i, frame->image(i));
            }
            display.present();
            ++count;
            skipped += frame->skipped();
            const auto ready = frame->timeline().sdk_ready_ns;
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(taken.time_since_epoch()).count();
            if (ready > 0 && ready <= now_ns)
            {
                handoff_ms += (now_ns - ready) / 1e6;
                ++timed;
            }
            const auto elapsed = std::chrono::duration<double>(taken - report).count();
            if (elapsed >= 5)
            {
                const auto fps = (count - previous) / elapsed;
                log->info("frames={} fps={:.2f} skipped={} local_handoff_ms={:.3f} samples={} (not PP2P)", count, fps,
                          skipped, timed ? handoff_ms / timed : 0, timed);
                display.title("CameraReader " + std::string(argv[1]) + " " + std::to_string(fps) + " fps");
                report = taken;
                previous = count;
                handoff_ms = 0;
                timed = 0;
            }
        }
        log->info("Finished: frames={} skipped={}", count, skipped);
        return 0;
    }
    catch (const std::exception& error)
    {
        isaaccapture::Logger::get("isaaccapture.examples.media_bridge.viewer")->error("{}", error.what());
        return 1;
    }
}
