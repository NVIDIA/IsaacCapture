// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "receiver.hpp"

#include <camera/options.hpp>
#include <log_bridge/logger.hpp>
#include <media_codec/decoder.hpp>
#include <media_transport/transport.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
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
    std::optional<camera::WritableImage> slot;
    mt::EncodedFrame encoded;
    std::uint64_t generation = 0;
};

class RemoteCamera final : public camera::CameraSource
{
public:
    RemoteCamera(const std::string& group,
                 const mt::Connection& connection,
                 const std::string& publisher,
                 const std::vector<std::string>& tracks,
                 std::shared_ptr<mt::Transport> transport)
        : transport_(std::move(transport)), tracks_(tracks)
    {
        description_.id = group;
        for (const auto& track : tracks)
        {
            auto subscriber = transport_->subscriber(connection, publisher, track);
            auto decoder = std::make_unique<mc::Decoder>(codec_for(subscriber->config().codec));
            subscriber->request_keyframe();
            streams_.push_back({ std::move(subscriber), std::move(decoder), {} });
        }
    }

    bool prepare()
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (std::chrono::steady_clock::now() < deadline)
        {
            for (std::size_t i = 0; i < streams_.size(); ++i)
            {
                if (!streams_[i].image)
                {
                    receive_stream(i, nullptr);
                }
            }
            if (!pair(nullptr))
            {
                continue;
            }
            for (std::size_t i = 0; i < streams_.size(); ++i)
            {
                auto stream = streams_[i].image->stream;
                const auto& track = tracks_[i];
                stream.id = description_.id + track.substr(track.find('/'));
                stream.frame_rate = streams_[i].subscriber->config().fps;
                description_.streams.push_back(std::move(stream));
            }
            for (auto& stream : streams_)
            {
                stream.image.reset();
            }
            return true;
        }
        return false;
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
                std::vector<std::jthread> receivers;
                try
                {
                    for (std::size_t i = 0; i < streams_.size(); ++i)
                    {
                        receivers.emplace_back(
                            [this, i, &output](std::stop_token token)
                            {
                                try
                                {
                                    while (!token.stop_requested() && !lost_.load())
                                    {
                                        {
                                            std::unique_lock lock(mutex_);
                                            changed_.wait(
                                                lock, token, [&] { return !streams_[i].image || lost_.load(); });
                                            if (token.stop_requested() || lost_.load())
                                            {
                                                break;
                                            }
                                        }
                                        receive_stream(i, &output);
                                    }
                                }
                                catch (const std::exception& error)
                                {
                                    fail(error);
                                }
                            });
                    }
                    std::unique_lock lock(mutex_);
                    while (!stop.stop_requested() && !lost_.load())
                    {
                        changed_.wait(lock, stop,
                                      [&]
                                      {
                                          return lost_.load() || std::all_of(streams_.begin(), streams_.end(),
                                                                             [](const auto& stream)
                                                                             { return stream.image.has_value(); });
                                      });
                        if (stop.stop_requested() || lost_.load())
                        {
                            break;
                        }
                        if (pair(&output))
                        {
                            publish(output);
                        }
                        changed_.notify_all();
                    }
                }
                catch (const std::exception& error)
                {
                    fail(error);
                }
                for (auto& receiver : receivers)
                {
                    receiver.request_stop();
                }
                receivers.clear(); // Finish decoder writes before returning slots or destroying output.
                release(output);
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
    void fail(const std::exception& error)
    {
        isaaccapture::Logger::get("isaaccapture.media_bridge.receiver")
            ->warn("Camera {} disconnected: {}", description_.id, error.what());
        {
            std::lock_guard lock(mutex_);
            lost_.store(true);
        }
        changed_.notify_all();
    }

    void receive_stream(std::size_t i, camera::FrameOutput* output)
    {
        auto& stream = streams_[i];
        auto& frame = stream.encoded;
        if (!stream.subscriber->next(frame, std::chrono::milliseconds(100)))
        {
            return;
        }
        std::optional<mc::Image> decoded;
        mc::Packet packet{ frame.data, frame.capture_ns, frame.sequence, frame.keyframe };
        stream.decoder->decode(packet,
                               [&](const mc::Image& image) -> mc::Decoder::Destination
                               {
                                   if (!output)
                                   {
                                       decoded = image;
                                       return {};
                                   }
                                   const auto& expected = description_.streams[i];
                                   if (image.stream.width != expected.width || image.stream.height != expected.height ||
                                       image.stream.slot_bytes != expected.slot_bytes ||
                                       image.stream.color_range != expected.color_range ||
                                       image.stream.color_matrix != expected.color_matrix)
                                   {
                                       throw std::runtime_error("Remote stream format changed; reconnecting camera");
                                   }
                                   // FrameOutput is a capture-thread interface; serialize its calls, not decoder work.
                                   std::lock_guard lock(mutex_);
                                   stream.slot = output->acquire(i);
                                   if (!stream.slot)
                                   {
                                       return {};
                                   }
                                   decoded = image;
                                   return { stream.slot->cuda, expected.slot_bytes };
                               });
        if (packet.needs_keyframe)
        {
            stream.subscriber->request_keyframe();
        }
        {
            std::lock_guard lock(mutex_);
            // The decoder has completed GPU writes before making this slot available to pairing.
            stream.image = decoded;
            stream.generation = frame.generation;
        }
        changed_.notify_all();
    }

    bool pair(camera::FrameOutput* output)
    {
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
        for (std::size_t i = 0; i < streams_.size(); ++i)
        {
            auto& stream = streams_[i];
            if (stream.image->sequence != latest)
            {
                if (output && stream.slot)
                {
                    output->abandon(i, stream.slot->slot);
                    stream.slot.reset();
                }
                stream.image.reset();
                matched = false;
            }
        }
        return matched;
    }

    void release(camera::FrameOutput& output)
    {
        for (std::size_t i = 0; i < streams_.size(); ++i)
        {
            auto& stream = streams_[i];
            if (stream.slot)
            {
                output.abandon(i, stream.slot->slot);
                stream.slot.reset();
            }
            stream.image.reset();
        }
    }

    void publish(camera::FrameOutput& output)
    {
        std::vector<camera::ImageInfo> images;
        for (const auto& stream : streams_)
        {
            camera::ImageInfo info;
            info.slot = stream.slot->slot;
            info.device_frame_id = stream.image->sequence;
            info.device_time_ns =
                stream.image->capture_ns ? static_cast<std::int64_t>(stream.image->capture_ns) : camera::TIME_UNKNOWN;
            images.push_back(info);
        }
        camera::FrameTimeline timeline;
        // Source capture stays in device_time_ns; it is not on this host's clock.
        timeline.sdk_ready_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        output.publish(images, timeline);
        for (auto& stream : streams_)
        {
            stream.slot.reset();
            stream.image.reset();
        }
    }

    std::shared_ptr<mt::Transport> transport_;
    std::vector<std::string> tracks_;
    camera::GroupDescription description_;
    std::vector<Stream> streams_;
    std::atomic<bool> lost_ = false;
    std::mutex mutex_;
    std::condition_variable_any changed_;
    std::jthread worker_;
};
}

camera::Backend receiver_backend()
{
    return {
        "media-bridge", "remote video published as local cameras",
        [pending = std::make_shared<std::map<std::string, std::unique_ptr<RemoteCamera>>>()](
            std::span<const camera::CameraConfig> configs) mutable
        {
            std::vector<camera::OpenedCamera> opened;
            for (const auto& config : configs)
            {
                camera::OptionReader options(config);
                const auto backend = options.text("transport", "tcp");
                mt::Connection connection;
                connection.url = options.text("url", "");
                const auto token_file = options.text("token_file", "");
                const auto publisher = options.text("publisher", "");
                const auto source_camera = options.text("camera", "");
                const auto selected = options.text("streams", "");
                options.finish();
                if (publisher.empty())
                {
                    options.fail("publisher is required and must match the sender participant identity");
                }
                if (connection.url.empty() || source_camera.empty() || selected.empty())
                {
                    options.fail(
                        "url, camera and comma-separated streams are required; transport stream discovery is not available");
                }
                if (source_camera.find('/') != std::string::npos)
                {
                    options.fail("camera must be an unqualified camera id");
                }
                std::vector<std::string> tracks;
                std::set<std::string> names;
                std::istringstream list(selected);
                for (std::string track; std::getline(list, track, ',');)
                {
                    const auto begin = track.find_first_not_of(" \t");
                    const auto end = track.find_last_not_of(" \t");
                    if (begin == std::string::npos)
                    {
                        options.fail("empty stream");
                    }
                    track = track.substr(begin, end - begin + 1);
                    if (track.find('/') != std::string::npos || !names.insert(track).second)
                    {
                        options.fail("streams must have distinct unqualified names");
                    }
                    tracks.push_back(source_camera + "/" + track);
                }
                if (tracks.empty() || selected.back() == ',')
                {
                    options.fail("streams must not be empty or end with a comma");
                }
                if (!token_file.empty())
                {
                    std::ifstream file(token_file);
                    if (!std::getline(file, connection.token) || connection.token.empty())
                    {
                        options.fail("cannot read token_file");
                    }
                }
                auto& source = (*pending)[config.id];
                // Invalid backend selection is configuration failure, not a retriable camera outage.
                auto transport = source ? nullptr : std::shared_ptr<mt::Transport>(mt::make_transport(backend));
                try
                {
                    if (!source)
                    {
                        source = std::make_unique<RemoteCamera>(
                            config.id, connection, publisher, tracks, std::move(transport));
                    }
                    // Discovery retries must retain subscriptions while a camera is off.
                    // The backend owns pending sources; CameraHost owns prepared sources.
                    if (source->prepare())
                    {
                        opened.push_back({ std::move(source), {} });
                        pending->erase(config.id);
                    }
                    else
                    {
                        opened.push_back({ {}, "Waiting for decodable camera frames" });
                    }
                }
                catch (const std::exception& error)
                {
                    pending->erase(config.id);
                    opened.push_back({ {}, error.what() });
                }
            }
            return opened;
        }
    };
}
}
