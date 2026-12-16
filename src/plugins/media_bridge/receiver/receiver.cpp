// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "receiver.hpp"

#include <camera/camera_host.hpp>
#include <camera/endpoint_path.hpp>
#include <log_bridge/logger.hpp>
#include <media_codec/decoder.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cuda_runtime_api.h>
#include <future>
#include <optional>
#include <thread>

namespace plugins::media_bridge
{
namespace
{
namespace mt = core::media_transport;
namespace mc = core::media_codec;
namespace camera = core::camera;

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

struct Stream
{
    std::unique_ptr<mt::Subscriber> subscriber;
    std::unique_ptr<mc::Decoder> decoder;
    std::optional<mc::Image> image;
    mt::EncodedFrame encoded;
    std::uint64_t generation = 0;
    std::chrono::steady_clock::time_point last_frame = std::chrono::steady_clock::now();
};

class RemoteCamera final : public camera::CameraSource
{
public:
    RemoteCamera(const Settings& settings,
                 const CameraSettings& config,
                 mt::Transport& transport,
                 const volatile std::sig_atomic_t& stopped)
    {
        description_.id = config.group;
        for (const auto& track : config.tracks)
        {
            auto subscriber = transport.subscriber(settings.connection, config.publisher, track);
            auto decoder = std::make_unique<mc::Decoder>(codec_for(subscriber->config().codec));
            subscriber->request_keyframe();
            streams_.push_back({ std::move(subscriber), std::move(decoder), {} });
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!stopped && std::chrono::steady_clock::now() < deadline)
        {
            if (!receive())
            {
                continue;
            }
            for (std::size_t i = 0; i < streams_.size(); ++i)
            {
                auto stream = streams_[i].image->stream;
                const auto& track = config.tracks[i];
                stream.id = track;
                stream.frame_rate = streams_[i].subscriber->config().fps;
                description_.streams.push_back(std::move(stream));
            }
            return;
        }
        throw std::runtime_error("Timed out waiting for decodable camera frames");
    }

    ~RemoteCamera() override
    {
        stop();
    }

    camera::GroupDescription describe() const override
    {
        return description_;
    }

    bool lost() const override
    {
        return lost_.load();
    }

    void start(camera::FrameOutput& output) override
    {
        worker_ = std::jthread(
            [this, &output](std::stop_token stop)
            {
                try
                {
                    while (!stop.stop_requested())
                    {
                        if (receive())
                        {
                            publish(output);
                        }
                    }
                }
                catch (const std::exception& error)
                {
                    isaaccapture::Logger::get("isaaccapture.media_bridge.receiver")
                        ->warn("Camera {} disconnected: {}", description_.id, error.what());
                    lost_.store(true);
                }
            });
    }

    void stop() override
    {
        if (worker_.joinable())
        {
            worker_.request_stop();
            worker_.join();
        }
    }

private:
    bool receive()
    {
        for (auto& stream : streams_)
        {
            if (stream.image)
            {
                continue;
            }
            auto& frame = stream.encoded;
            if (!stream.subscriber->next(frame, std::chrono::milliseconds(100)))
            {
                // An open connection can outlive its sender's capture loop.
                if (std::chrono::steady_clock::now() - stream.last_frame >= std::chrono::seconds(5))
                {
                    throw std::runtime_error("No video frames for five seconds: " + stream.subscriber->config().track);
                }
                continue;
            }
            stream.last_frame = std::chrono::steady_clock::now();
            mc::Packet packet{ frame.data, frame.capture_ns, frame.sequence, frame.keyframe };
            mc::Image image;
            if (stream.decoder->decode(packet, image))
            {
                stream.image = std::move(image);
                stream.generation = frame.generation;
            }
            if (packet.needs_keyframe)
            {
                stream.subscriber->request_keyframe();
            }
        }
        if (std::any_of(streams_.begin(), streams_.end(), [](const auto& stream) { return !stream.image; }))
        {
            return false;
        }
        const auto generation = streams_.front().generation;
        if (std::any_of(streams_.begin(), streams_.end(),
                        [generation](const auto& stream) { return stream.generation != generation; }))
        {
            throw std::runtime_error("Camera publication generation changed; reconnecting group");
        }
        // A camera group represents one acquisition, never unrelated eyes from different frames.
        const auto latest =
            std::max_element(streams_.begin(), streams_.end(),
                             [](const auto& a, const auto& b) { return a.image->sequence < b.image->sequence; })
                ->image->sequence;
        bool matched = true;
        for (auto& stream : streams_)
        {
            if (stream.image->sequence != latest)
            {
                stream.image.reset();
                matched = false;
            }
        }
        return matched;
    }

    void publish(camera::FrameOutput& output)
    {
        std::vector<camera::ImageInfo> images;
        try
        {
            for (std::size_t i = 0; i < streams_.size(); ++i)
            {
                const auto& image = *streams_[i].image;
                const auto& expected = description_.streams[i];
                if (image.stream.width != expected.width || image.stream.height != expected.height ||
                    image.stream.slot_bytes != expected.slot_bytes || image.stream.color_range != expected.color_range ||
                    image.stream.color_matrix != expected.color_matrix)
                {
                    throw std::runtime_error("Remote stream format changed; restart the receiver with its readers");
                }
                auto slot = output.acquire(i);
                if (!slot)
                {
                    break;
                }
                camera::ImageInfo info;
                info.slot = slot->slot;
                info.device_frame_id = image.sequence;
                info.device_time_ns =
                    image.capture_ns ? static_cast<std::int64_t>(image.capture_ns) : camera::TIME_UNKNOWN;
                images.push_back(info);
                const auto status = cudaMemcpy(reinterpret_cast<void*>(slot->cuda), image.pixels.get(),
                                               expected.slot_bytes, cudaMemcpyDeviceToDevice);
                if (status != cudaSuccess)
                {
                    throw std::runtime_error(cudaGetErrorString(status));
                }
            }
            const auto completed = cudaDeviceSynchronize();
            if (completed != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(completed));
            }
            if (images.size() == streams_.size())
            {
                camera::FrameTimeline timeline;
                // capture_ns is unknown on this host; preserve the source clock in device_time_ns.
                timeline.sdk_ready_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now().time_since_epoch())
                                            .count();
                output.publish(images, timeline);
                images.clear();
            }
        }
        catch (...)
        {
            for (std::size_t i = 0; i < images.size(); ++i)
            {
                output.abandon(i, images[i].slot);
            }
            throw;
        }
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            output.abandon(i, images[i].slot);
        }
        for (auto& stream : streams_)
        {
            stream.image.reset();
        }
    }

    camera::GroupDescription description_;
    std::vector<Stream> streams_;
    std::atomic<bool> lost_ = false;
    std::jthread worker_;
};
}

void run_receiver(const Settings& settings, const volatile std::sig_atomic_t& stopped)
{
    auto transport = mt::make_transport(settings.backend);
    const auto endpoint = settings.endpoint.empty() ? camera::default_endpoint_path("media-bridge") : settings.endpoint;
    camera::prepare_endpoint_directory(endpoint);
    camera::CameraHost host(endpoint);
    host.start();

    struct Pending
    {
        bool active = false;
        std::future<std::unique_ptr<RemoteCamera>> opening;
        std::chrono::steady_clock::time_point retry{};
    };

    std::vector<Pending> pending(settings.cameras.size());
    auto log = isaaccapture::Logger::get("isaaccapture.media_bridge.receiver");
    auto report = std::chrono::steady_clock::now();
    while (!stopped)
    {
        for (const auto& lost : host.release_lost())
        {
            for (std::size_t i = 0; i < pending.size(); ++i)
            {
                if (settings.cameras[i].group == lost)
                {
                    pending[i].active = false;
                }
            }
        }
        for (std::size_t i = 0; i < pending.size(); ++i)
        {
            auto& state = pending[i];
            if (state.active)
            {
                continue;
            }
            if (state.opening.valid())
            {
                if (state.opening.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                {
                    continue;
                }
                try
                {
                    host.add_camera(state.opening.get());
                    state.active = true;
                    log->info("Publishing camera {} at {}", settings.cameras[i].group, endpoint);
                }
                catch (const std::exception& error)
                {
                    log->warn("Camera {} unavailable: {}; retrying", settings.cameras[i].group, error.what());
                    state.retry = std::chrono::steady_clock::now() + std::chrono::seconds(1);
                }
            }
            else if (std::chrono::steady_clock::now() >= state.retry)
            {
                state.opening = std::async(
                    std::launch::async, [&, i]
                    { return std::make_unique<RemoteCamera>(settings, settings.cameras[i], *transport, stopped); });
            }
        }
        if (std::chrono::steady_clock::now() - report >= std::chrono::seconds(5))
        {
            host.log_activity();
            report = std::chrono::steady_clock::now();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    host.stop();
}
}
