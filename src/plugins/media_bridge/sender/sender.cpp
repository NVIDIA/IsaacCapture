// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "sender.hpp"

#include <camera/camera_reader.hpp>
#include <log_bridge/logger.hpp>
#include <media_codec/encoder.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <thread>

namespace plugins::media_bridge
{
namespace
{
namespace mt = core::media_transport;
namespace mc = core::media_codec;

struct Stream
{
    std::size_t index;
    std::unique_ptr<mc::Encoder> encoder;
    std::unique_ptr<mt::Publisher> publisher;
    bool keyframe = true;
    mt::EncodedFrame output;
};

mc::Codec codec_for(mt::VideoCodec codec)
{
    switch (codec)
    {
    case mt::VideoCodec::H264:
        return mc::Codec::H264;
    case mt::VideoCodec::HEVC:
        return mc::Codec::HEVC;
    case mt::VideoCodec::AV1:
        return mc::Codec::AV1;
    }
    throw std::invalid_argument("Unsupported codec");
}

void send_camera(const Settings& settings, const CameraSettings& camera, mt::Transport& transport, std::stop_token stop)
{
    auto log = isaaccapture::Logger::get("isaaccapture.media_bridge.sender");
    while (!stop.stop_requested())
    {
        try
        {
            auto reader = core::camera::CameraReader::open(camera.group);
            std::vector<Stream> streams;
            const auto& description = reader.group();
            for (std::size_t i = 0; i < description.streams.size(); ++i)
            {
                const auto& input = description.streams[i];
                const auto& track = input.id;
                if (!camera.tracks.empty() &&
                    std::find(camera.tracks.begin(), camera.tracks.end(), track) == camera.tracks.end())
                {
                    continue;
                }
                mt::VideoConfig config;
                config.track = track;
                config.width = input.width;
                config.height = input.height;
                if (!std::isfinite(input.frame_rate) || input.frame_rate < 1 || input.frame_rate > 240 ||
                    std::abs(input.frame_rate - std::round(input.frame_rate)) > 0.01)
                {
                    throw std::invalid_argument("Camera frame rate must be an integer in 1..240");
                }
                config.fps = static_cast<std::uint32_t>(std::round(input.frame_rate));
                config.bitrate_bps = settings.bitrate;
                config.codec = settings.codec;
                mt::validate_video_config(config);
                mc::EncoderOptions options;
                options.codec = codec_for(settings.codec);
                options.idr_frames = settings.idr_frames;
                options = mc::encoder_options_for_stream(input, options);
                auto encoder = mc::make_encoder(config.width, config.height, config.fps, config.bitrate_bps,
                                                input.memory == core::camera::MemoryKind::DMABUF, options);
                streams.push_back({ i, std::move(encoder), transport.publisher(settings.connection, config), true, {} });
            }
            if (streams.empty() || (!camera.tracks.empty() && streams.size() != camera.tracks.size()))
            {
                throw std::invalid_argument("Requested camera tracks are not published");
            }
            log->info("Sending camera {} with {} streams", camera.group, streams.size());
            auto last = std::chrono::steady_clock::now();
            std::random_device random;
            const auto generation = (std::uint64_t(random()) << 32) | random();
            std::uint64_t sequence = 0;
            while (!stop.stop_requested())
            {
                auto frame = reader.next(std::chrono::milliseconds(100));
                if (!frame)
                {
                    continue;
                }
                ++sequence;
                for (auto& stream : streams)
                {
                    const auto feedback = stream.publisher->feedback();
                    if (!feedback.ready)
                    {
                        stream.keyframe = true;
                        continue;
                    }
                    if (feedback.target_bitrate_bps)
                    {
                        stream.encoder->set_bitrate(static_cast<std::uint32_t>(
                            std::clamp<std::uint64_t>(*feedback.target_bitrate_bps, 100000, settings.bitrate)));
                    }
                    stream.encoder->prepare_input(frame->image(stream.index));
                    auto& encoded = stream.output;
                    // Skips before encoding do not break codec references.
                    encoded.sequence = sequence;
                    encoded.generation = generation;
                    encoded.capture_ns = frame->timeline().capture_ns > 0 ? frame->timeline().capture_ns : 0;
                    encoded.data =
                        stream.encoder->encode(encoded.capture_ns / 1000,
                                               stream.keyframe || feedback.keyframe_requested, std::move(encoded.data));
                    encoded.keyframe = stream.encoder->keyframe(encoded.data);
                    stream.keyframe = !stream.publisher->publish(std::move(encoded));
                }
                if (std::chrono::steady_clock::now() - last > std::chrono::seconds(5))
                {
                    log->debug("Camera {} source sequence={}", camera.group, frame->sequence());
                    last = std::chrono::steady_clock::now();
                }
            }
        }
        catch (const std::exception& error)
        {
            log->warn("Camera {} unavailable: {}; retrying", camera.group, error.what());
            for (int i = 0; i < 10 && !stop.stop_requested(); ++i)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    }
}
}

void run_sender(const Settings& settings, const volatile std::sig_atomic_t& stopped)
{
    auto transport = core::media_transport::make_transport(settings.backend);
    std::vector<std::jthread> workers;
    for (const auto& camera : settings.cameras)
    {
        workers.emplace_back([&, camera](std::stop_token stop) { send_camera(settings, camera, *transport, stop); });
    }
    while (!stopped)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    for (auto& worker : workers)
    {
        worker.request_stop();
    }
}
}
