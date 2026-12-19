// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "sender.hpp"

#include <camera/camera_reader.hpp>
#include <log_bridge/logger.hpp>
#include <media_codec/encoder.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>

namespace plugins::media_bridge
{
namespace
{
namespace mt = core::media_transport;
namespace mc = core::media_codec;

class Stream
{
public:
    Stream(std::size_t index,
           std::unique_ptr<mc::Encoder> encoder,
           std::unique_ptr<mt::Publisher> publisher,
           std::uint32_t bitrate)
        : index_(index),
          encoder_(std::move(encoder)),
          publisher_(std::move(publisher)),
          bitrate_(bitrate),
          worker_([this](std::stop_token stop) { run(stop); })
    {
    }

    ~Stream()
    {
        worker_.request_stop();
        changed_.notify_all();
    }

    void submit(const core::camera::FrameSet& frame, std::uint64_t sequence, std::uint64_t generation)
    {
        std::lock_guard lock(mutex_);
        frame_ = &frame;
        output_.sequence = sequence;
        output_.generation = generation;
        failure_ = {};
        pending_ = true;
        changed_.notify_all();
    }

    std::exception_ptr wait()
    {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] { return !pending_; });
        return failure_;
    }

private:
    void encode()
    {
        const auto feedback = publisher_->feedback();
        if (!feedback.ready)
        {
            keyframe_ = true;
            return;
        }
        if (feedback.target_bitrate_bps)
        {
            encoder_->set_bitrate(
                static_cast<std::uint32_t>(std::clamp<std::uint64_t>(*feedback.target_bitrate_bps, 100000, bitrate_)));
        }
        output_.capture_ns = frame_->timeline().capture_ns > 0 ? frame_->timeline().capture_ns : 0;
        auto encoded = encoder_->encode(frame_->image(index_), output_.capture_ns / 1000,
                                        keyframe_ || feedback.keyframe_requested, std::move(output_.data));
        output_.data = std::move(encoded.data);
        output_.keyframe = encoded.keyframe;
        keyframe_ = !publisher_->publish(std::move(output_));
    }

    void run(std::stop_token stop)
    {
        std::unique_lock lock(mutex_);
        while (changed_.wait(lock, stop, [this] { return pending_; }))
        {
            lock.unlock();
            std::exception_ptr failure;
            try
            {
                encode();
            }
            catch (...)
            {
                failure = std::current_exception();
            }
            lock.lock();
            failure_ = failure;
            pending_ = false;
            changed_.notify_all();
        }
    }

    std::size_t index_;
    std::unique_ptr<mc::Encoder> encoder_;
    std::unique_ptr<mt::Publisher> publisher_;
    std::uint32_t bitrate_;
    bool keyframe_ = true;
    mt::EncodedFrame output_;
    const core::camera::FrameSet* frame_ = nullptr;
    std::mutex mutex_;
    std::condition_variable_any changed_;
    bool pending_ = false;
    std::exception_ptr failure_;
    std::jthread worker_;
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
    std::string last_error;
    while (!stop.stop_requested())
    {
        try
        {
            auto reader = core::camera::CameraReader::open(camera.group);
            std::vector<std::unique_ptr<Stream>> streams;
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
                auto encoder = mc::make_encoder(input, config.bitrate_bps, options);
                streams.push_back(std::make_unique<Stream>(
                    i, std::move(encoder), transport.publisher(settings.connection, config), settings.bitrate));
            }
            if (streams.empty() || (!camera.tracks.empty() && streams.size() != camera.tracks.size()))
            {
                throw std::invalid_argument("Requested camera tracks are not published");
            }
            last_error.clear();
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
                    stream->submit(*frame, sequence, generation);
                }
                // Every worker must release the shared capture before the frame or camera can go away.
                std::exception_ptr failure;
                for (auto& stream : streams)
                {
                    if (auto error = stream->wait())
                    {
                        failure = error;
                    }
                }
                if (failure)
                {
                    std::rethrow_exception(failure);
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
            if (last_error != error.what())
            {
                last_error = error.what();
                log->warn("Camera {} unavailable: {}; retrying", camera.group, last_error);
            }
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
