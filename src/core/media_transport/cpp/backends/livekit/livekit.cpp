// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "backend.hpp"
#include "rtp.hpp"

#include <livekit/encoded_video_source.h>
#include <livekit/livekit.h>
#include <log_bridge/logger.hpp>
#include <media_transport/transport.hpp>

#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <stdexcept>

namespace core::media_transport
{
namespace
{
namespace mt = core::media_transport;
std::mutex sdk_mutex;
unsigned sdk_users = 0;

struct SdkLease
{
    SdkLease()
    {
        std::lock_guard lock(sdk_mutex);
        if (!sdk_users)
        {
            livekit::initialize(livekit::LogLevel::Warn);
        }
        ++sdk_users;
    }

    ~SdkLease()
    {
        std::lock_guard lock(sdk_mutex);
        if (!--sdk_users)
        {
            try
            {
                livekit::shutdown();
            }
            catch (...)
            {
                isaaccapture::Logger::get("isaaccapture.transport.livekit")->warn("SDK shutdown failed");
            }
        }
    }
};

class VideoRoom final : private livekit::RoomDelegate
{
    SdkLease sdk;

public:
    explicit VideoRoom(const Connection& connection)
    {
        if (!connection.url.starts_with("wss://") || connection.token.empty())
        {
            throw std::invalid_argument("LiveKit requires a trusted wss:// endpoint and token");
        }
        room.setDelegate(this);
        livekit::RoomOptions options;
        options.auto_subscribe = false;
        options.dynacast = false;
        if (!room.connect(connection.url, connection.token, options))
        {
            throw std::runtime_error("LiveKit connection failed");
        }
    }

    ~VideoRoom()
    {
        try
        {
            room.disconnect();
        }
        catch (...)
        {
        }
        room.setDelegate(nullptr);
    }

    bool finished() const
    {
        return ended.load();
    }

private:
    void onDisconnected(livekit::Room&, const livekit::DisconnectedEvent&) override
    {
        ended = true;
    }

    void onRoomEos(livekit::Room&, const livekit::RoomEosEvent&) override
    {
        ended = true;
    }

    std::atomic<bool> ended = false;

public:
    livekit::Room room;
};

class Publisher final : public mt::Publisher
{
public:
    Publisher(std::shared_ptr<VideoRoom> room_connection, const mt::VideoConfig& v)
        : config(v), connection(std::move(room_connection))
    {
        if (v.codec != mt::VideoCodec::H264)
        {
            throw std::invalid_argument("This LiveKit provider currently supports H.264 only; use TCP for HEVC/AV1");
        }
        if (v.track.empty() || !v.width || !v.height || v.width > 8192 || v.height > 8192 || !v.fps || v.fps > 120 ||
            !v.bitrate_bps)
        {
            throw std::invalid_argument("Invalid H.264 video configuration");
        }
        source = std::make_shared<livekit::EncodedVideoSource>(livekit::VideoCodec::H264, v.width, v.height);
        track = livekit::LocalVideoTrack::createLocalVideoTrack(v.track, source);
        livekit::TrackPublishOptions publish;
        publish.source = livekit::TrackSource::SOURCE_CAMERA;
        publish.video_codec = livekit::VideoCodec::H264;
        publish.video_encoder = livekit::VideoEncoderBackend::PreEncoded;
        publish.simulcast = false;
        publish.video_encoding = livekit::VideoEncodingOptions{ v.bitrate_bps, static_cast<double>(v.fps) };
        publish.frame_metadata_features = livekit::FrameMetadataFeatures{ true, true, true };
        auto participant = connection->room.localParticipant().lock();
        if (!participant)
        {
            throw std::runtime_error("No local participant");
        }
        participant->publishTrack(track, publish);
    }

    ~Publisher() override
    {
        try
        {
            if (auto p = connection->room.localParticipant().lock())
            {
                p->unpublishTrack(track->sid());
            }
            track.reset();
            source.reset();
        }
        catch (const std::exception& e)
        {
            isaaccapture::Logger::get("isaaccapture.transport.livekit")->warn("Publisher shutdown: {}", e.what());
        }
    }

    mt::Feedback feedback() override
    {
        auto f = source->takeFeedback();
        mt::Feedback result;
        result.keyframe_requested = f.keyframe_requested;
        if (f.rate_control)
        {
            result.target_bitrate_bps = f.rate_control->target_bitrate_bps;
        }
        return result;
    }

    bool publish(mt::EncodedFrame&& frame) override
    {
        // A native source may still accept buffers after the room has permanently ended.
        if (connection->finished())
        {
            throw std::runtime_error("LiveKit room disconnected");
        }
        if (frame.data.empty())
        {
            throw std::invalid_argument("Empty access unit");
        }
        livekit::EncodedVideoSource::Frame out;
        out.width = config.width;
        out.height = config.height;
        out.is_keyframe = frame.keyframe;
        out.timestamp_us =
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        out.data = std::move(frame.data);
        livekit::VideoFrameMetadata metadata;
        metadata.frame_id = static_cast<std::uint32_t>(frame.sequence);
        metadata.user_timestamp_us = frame.capture_ns / 1000;
        std::vector<std::uint8_t> descriptor{ 'M', 'V', 'C', '2' };
        const auto append = [&](std::uint64_t value, unsigned bytes)
        {
            for (unsigned i = 0; i < bytes; ++i)
            {
                descriptor.push_back(static_cast<std::uint8_t>(value >> (i * 8)));
            }
        };
        append(config.width, 4);
        append(config.height, 4);
        append(config.fps, 4);
        append(config.bitrate_bps, 4);
        append(frame.sequence, 8);
        append(frame.generation, 8);
        metadata.user_data = std::move(descriptor);
        out.metadata = metadata;
        const bool accepted = source->captureFrame(out);
        // captureFrame consumes/copies the SDK input synchronously.
        frame.data = std::move(out.data);
        frame.data.clear();
        return accepted;
    }

private:
    mt::VideoConfig config;
    std::shared_ptr<VideoRoom> connection;
    std::shared_ptr<livekit::EncodedVideoSource> source;
    std::shared_ptr<livekit::LocalVideoTrack> track;
};

class LiveKitTransport final : public mt::Transport
{
public:
    std::unique_ptr<mt::Publisher> publisher(const Connection& connection, const VideoConfig& config) override
    {
        validate_video_config(config);
        std::shared_ptr<RoomEntry> entry;
        {
            std::lock_guard lock(mutex);
            std::erase_if(rooms,
                          [](const auto& item)
                          {
                              const auto& candidate = item.second;
                              // A publisher can own the entry while still waiting for its identity lock.
                              if (candidate.use_count() != 1)
                                  return false;
                              std::unique_lock prune(candidate->mutex, std::try_to_lock);
                              return prune.owns_lock() && candidate->room.expired();
                          });
            auto& slot = rooms[{ connection.url, connection.token }];
            if (!slot)
                slot = std::make_shared<RoomEntry>();
            entry = slot;
        }
        std::shared_ptr<VideoRoom> room;
        {
            std::lock_guard lock(entry->mutex);
            room = entry->room.lock();
            if (!room || room->finished())
            {
                room = std::make_shared<VideoRoom>(connection);
                entry->room = room;
            }
        }
        return std::make_unique<Publisher>(std::move(room), config);
    }

    std::unique_ptr<mt::Subscriber> subscriber(const Connection& c,
                                               const std::string& publisher,
                                               const std::string& track) override
    {
        return make_rtp_subscriber(c, publisher, track);
    }

private:
    struct RoomEntry
    {
        std::mutex mutex;
        std::weak_ptr<VideoRoom> room;
    };
    std::mutex mutex;
    std::map<std::pair<std::string, std::string>, std::shared_ptr<RoomEntry>> rooms;
};
}

std::unique_ptr<Transport> make_livekit_transport()
{
    return std::make_unique<LiveKitTransport>();
}
}
