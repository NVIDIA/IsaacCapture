// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <livekit/encoded_video_source.h>
#include <livekit/livekit.h>
#include <livekit/stats.h>
#include <livekit/video_stream.h>
#include <log_bridge/logger.hpp>
#include <media_profiling/video_timing.hpp>
#include <media_transport/transport.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>
#include <vector>
namespace
{
namespace mt = isaaccapture::media_transport;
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
void validate(const mt::Connection& c)
{
    if (c.url.rfind("wss://", 0) != 0 || c.token.empty())
        throw std::invalid_argument("LiveKit requires a wss:// URL (trusted TLS certificate) and token");
}
class Selection : public livekit::RoomDelegate
{
public:
    std::string publisher, name;
    void request(livekit::RemoteParticipant* participant,
                 const std::shared_ptr<livekit::RemoteTrackPublication>& publication)
    {
        if (!participant || !publication || participant->identity() != publisher || publication->name() != name)
            return;
        std::lock_guard guard(mutex);
        if (!ended && std::find(requested.begin(), requested.end(), publication) == requested.end())
        {
            requested.push_back(publication);
            pending.push_back(publication);
        }
    }
    void close() noexcept
    {
        std::vector<std::shared_ptr<livekit::RemoteTrackPublication>> publications;
        {
            std::lock_guard guard(mutex);
            ended = true;
            publications.swap(requested);
            pending.clear();
        }
        for (auto& publication : publications)
            try
            {
                publication->setSubscribed(false);
            }
            catch (...)
            {
                isaaccapture::Logger::get("isaaccapture.transport.livekit")->warn("Unsubscribe failed");
            }
    }
    void onTrackPublished(livekit::Room&, const livekit::TrackPublishedEvent& event) override
    {
        if (event.publication)
            request(event.participant, event.publication);
        else if (event.participant)
        {
            // SDK 1.13.1 may omit the publication in this event; the participant owns it.
            for (const auto& entry : event.participant->trackPublications())
                request(event.participant, entry.second);
        }
    }
    void onDisconnected(livekit::Room&, const livekit::DisconnectedEvent&) override
    {
        std::lock_guard guard(mutex);
        ended = true;
    }
    void onTrackSubscribed(livekit::Room&, const livekit::TrackSubscribedEvent& event) override
    {
        if (!event.participant || !event.track || event.participant->identity() != publisher ||
            event.track->name() != name)
            return;
        std::lock_guard guard(mutex);
        if (!ended && !track)
            track = event.track;
    }
    void onTrackUnsubscribed(livekit::Room&, const livekit::TrackUnsubscribedEvent& event) override
    {
        std::lock_guard guard(mutex);
        if (track && event.track && track->sid() == event.track->sid())
            ended = true;
    }
    std::shared_ptr<livekit::Track> selected()
    {
        std::vector<std::shared_ptr<livekit::RemoteTrackPublication>> publications;
        {
            std::lock_guard guard(mutex);
            if (ended)
                return {};
            publications.swap(pending);
        }
        // Subscription requests execute on the application thread, never an SDK callback.
        for (auto& publication : publications)
        {
            publication->setSubscribed(true);
            if (auto existing = publication->track())
            {
                std::lock_guard guard(mutex);
                if (!ended && !track)
                    track = std::move(existing);
            }
        }
        std::lock_guard guard(mutex);
        return track;
    }
    bool finished()
    {
        std::lock_guard guard(mutex);
        return ended;
    }

private:
    std::mutex mutex;
    std::shared_ptr<livekit::Track> track;
    std::vector<std::shared_ptr<livekit::RemoteTrackPublication>> requested, pending;
    bool ended = false;
};
// One room per connection: reconnecting the same identity for another track evicts it.
class VideoRoom final : private livekit::RoomDelegate
{
public:
    explicit VideoRoom(const mt::Connection& c)
    {
        validate(c);
        if (c.immediate_playout)
            throw std::runtime_error("Immediate playout is not supported by the stock C++ receive provider");
        room.setDelegate(this);
        livekit::RoomOptions options;
        options.auto_subscribe = false;
        options.dynacast = false;
        if (!room.connect(c.url, c.token, options))
            throw std::runtime_error("LiveKit video connection failed");
    }
    ~VideoRoom()
    {
        try
        {
            room.disconnect();
        }
        catch (const std::exception& e)
        {
            isaaccapture::Logger::get("isaaccapture.transport.livekit")->warn("Video shutdown: {}", e.what());
        }
        room.setDelegate(nullptr);
    }
    std::shared_ptr<Selection> select(const std::string& publisher, const std::string& name)
    {
        std::lock_guard lock(mutex);
        if (ended)
            throw std::runtime_error("LiveKit video room has ended");
        for (auto& entry : selections)
            if (entry.selection->publisher == publisher && entry.selection->name == name)
            {
                ++entry.users;
                return entry.selection;
            }
        auto result = std::make_shared<Selection>();
        result->publisher = publisher;
        result->name = name;
        try
        {
            for (const auto& weak : room.remoteParticipants())
                if (auto participant = weak.lock())
                    for (const auto& entry : participant->trackPublications())
                        result->request(participant.get(), entry.second);
            selections.push_back({ result, 1 });
        }
        catch (...)
        {
            result->close();
            throw;
        }
        return result;
    }
    std::shared_ptr<mt::MessageInbox> messages(const mt::MessageConfig& config)
    {
        auto result = std::make_shared<mt::MessageInbox>(config);
        std::lock_guard lock(mutex);
        if (ended)
            throw std::runtime_error("LiveKit room has ended");
        std::erase_if(inboxes, [](const auto& inbox) { return inbox.expired(); });
        inboxes.push_back(result);
        return result;
    }
    void remove_messages(const std::shared_ptr<mt::MessageInbox>& target)
    {
        std::lock_guard lock(mutex);
        std::erase_if(inboxes,
                      [&](const auto& weak)
                      {
                          auto inbox = weak.lock();
                          return !inbox || inbox == target;
                      });
    }
    void release(const std::shared_ptr<Selection>& selection)
    {
        bool last = false;
        {
            std::lock_guard lock(mutex);
            for (auto it = selections.begin(); it != selections.end(); ++it)
                if (it->selection == selection)
                {
                    if (--it->users == 0)
                    {
                        selections.erase(it);
                        last = true;
                    }
                    break;
                }
        }
        if (last)
            selection->close();
    }
    bool finished()
    {
        std::lock_guard lock(mutex);
        return ended;
    }

private:
    void onUserPacketReceived(livekit::Room&, const livekit::UserDataPacketEvent& event) override
    {
        if (!event.participant)
            return;
        std::lock_guard lock(mutex);
        for (auto it = inboxes.begin(); it != inboxes.end();)
            if (auto inbox = it->lock())
            {
                inbox->push(
                    event.participant->identity(), event.topic, event.data,
                    event.kind == livekit::DataPacketKind::Reliable ? mt::Delivery::Reliable : mt::Delivery::Lossy);
                ++it;
            }
            else
                it = inboxes.erase(it);
    }
    void onRoomEos(livekit::Room&, const livekit::RoomEosEvent&) override
    {
        std::lock_guard lock(mutex);
        ended = true;
    }
    std::vector<std::weak_ptr<mt::MessageInbox>> inboxes;
    std::vector<std::shared_ptr<Selection>> snapshot()
    {
        std::lock_guard lock(mutex);
        std::vector<std::shared_ptr<Selection>> result;
        for (const auto& entry : selections)
            result.push_back(entry.selection);
        return result;
    }
    void onTrackPublished(livekit::Room& r, const livekit::TrackPublishedEvent& e) override
    {
        for (auto& s : snapshot())
            s->onTrackPublished(r, e);
    }
    void onTrackSubscribed(livekit::Room& r, const livekit::TrackSubscribedEvent& e) override
    {
        for (auto& s : snapshot())
            s->onTrackSubscribed(r, e);
    }
    void onTrackUnsubscribed(livekit::Room& r, const livekit::TrackUnsubscribedEvent& e) override
    {
        for (auto& s : snapshot())
            s->onTrackUnsubscribed(r, e);
    }
    void onDisconnected(livekit::Room& r, const livekit::DisconnectedEvent& e) override
    {
        {
            std::lock_guard lock(mutex);
            ended = true;
        }
        for (auto& s : snapshot())
            s->onDisconnected(r, e);
    }
    std::mutex mutex;
    struct SelectionEntry
    {
        std::shared_ptr<Selection> selection;
        std::size_t users;
    };
    std::vector<SelectionEntry> selections;
    bool ended = false;

public:
    // Destroy the SDK room before callback state, including failed construction.
    livekit::Room room;
};
class Reader
{
public:
    explicit Reader(const std::shared_ptr<livekit::Track>& track, bool gpu)
    {
        livekit::VideoStream::Options options;
        options.capacity = 1;
        options.format = livekit::VideoBufferType::RGBA;
        stream = livekit::VideoStream::fromTrack(track, options);
        worker = std::thread(
            [this, gpu]
            {
                try
                {
                    livekit::VideoFrameEvent event{};
                    if (gpu)
                        throw std::runtime_error("GPU decode requires the LiveKit RTP receive provider");
                    while (stream->read(event))
                    {
                        mt::DecodedFrame out;
                        auto begin = timing::now();
                        std::uint64_t arrival = 0; // Stock decoded callbacks cannot identify encoded arrival.
                        const auto ready = timing::now();
                        if (!gpu)
                        {
                            if (event.frame.type() != livekit::VideoBufferType::RGBA)
                                throw std::runtime_error("Unexpected pixel format");
                            auto pixels = std::make_shared<livekit::VideoFrame>(std::move(event.frame));
                            out.width = pixels->width();
                            out.height = pixels->height();
                            out.byte_size = pixels->dataSize();
                            out.pixels = std::shared_ptr<const std::uint8_t>(pixels, pixels->data());
                        }
                        out.transport_available_ns = arrival;
                        out.decode_begin_ns = begin;
                        out.decode_ready_ns = ready;
                        const auto& metadata = event.metadata;
                        if (metadata)
                        {
                            out.frame_id = metadata->frame_id;
                            out.sender_timestamp_us = metadata->user_timestamp_us;
                            if (metadata->user_data)
                                out.timing = timing::unpack(*metadata->user_data);
                        }
                        std::lock_guard guard(mutex);
                        ++received;
                        if (latest)
                            ++overwritten;
                        latest = std::move(out);
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard guard(mutex);
                    error = e.what();
                }
                catch (...)
                {
                    std::lock_guard guard(mutex);
                    error = "LiveKit reader failed with a non-standard exception";
                }
                std::lock_guard guard(mutex);
                ended = true;
            });
    }
    ~Reader()
    {
        stream->close();
        if (worker.joinable())
            worker.join();
    }
    std::optional<mt::DecodedFrame> take()
    {
        std::lock_guard guard(mutex);
        if (!error.empty())
            throw std::runtime_error(error);
        auto result = std::move(latest);
        latest.reset();
        return result;
    }
    bool finished()
    {
        std::lock_guard guard(mutex);
        return ended;
    }
    std::pair<std::uint64_t, std::uint64_t> counts()
    {
        std::lock_guard guard(mutex);
        return { received, overwritten };
    }

private:
    std::shared_ptr<livekit::VideoStream> stream;
    std::thread worker;
    std::mutex mutex;
    std::optional<mt::DecodedFrame> latest;
    std::string error;
    bool ended = false;
    std::uint64_t received = 0, overwritten = 0;
};

class Publisher final : public mt::Publisher
{
public:
    Publisher(std::shared_ptr<VideoRoom> room_connection, const mt::VideoConfig& v)
        : config(v), connection(std::move(room_connection))
    {
        if (v.codec != mt::VideoCodec::H264)
            throw std::invalid_argument("This LiveKit provider currently supports H.264 only; use TCP for HEVC/AV1");
        if (v.track.empty() || !v.width || !v.height || v.width > 8192 || v.height > 8192 || !v.fps || v.fps > 120 ||
            !v.bitrate_bps)
            throw std::invalid_argument("Invalid H.264 video configuration");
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
            throw std::runtime_error("No local participant");
        participant->publishTrack(track, publish);
    }
    ~Publisher() override
    {
        try
        {
            if (auto p = connection->room.localParticipant().lock())
                p->unpublishTrack(track->sid());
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
        report_stats();
        auto f = source->takeFeedback();
        mt::Feedback result;
        result.keyframe_requested = f.keyframe_requested;
        if (f.rate_control)
            result.target_bitrate_bps = f.rate_control->target_bitrate_bps;
        return result;
    }
    bool publish(mt::EncodedFrame frame) override
    {
        // A native source may still accept buffers after the room has permanently ended.
        if (connection->finished())
            return false;
        if (frame.data.empty() || !frame.timestamp_us)
            throw std::invalid_argument("Empty access unit or invalid sender timestamp");
        livekit::EncodedVideoSource::Frame out;
        out.width = config.width;
        out.height = config.height;
        out.is_keyframe = frame.keyframe;
        out.timestamp_us = frame.timestamp_us;
        out.data = std::move(frame.data);
        livekit::VideoFrameMetadata metadata;
        metadata.frame_id = frame.frame_id;
        metadata.user_timestamp_us = frame.timestamp_us;
        if (frame.timing)
        {
            frame.timing->sender_ns[5] = timing::now();
            metadata.user_data = timing::pack(*frame.timing);
        }
        metadata.user_data =
            timing::envelope(++access_unit_sequence, metadata.user_data.value_or(std::vector<std::uint8_t>{}));
        out.metadata = metadata;
        return source->captureFrame(out);
    }

private:
    std::uint64_t access_unit_sequence = 0;
    void report_stats()
    {
        auto logger = isaaccapture::Logger::get("isaaccapture.transport.livekit");
        if (!logger->should_log(spdlog::level::debug))
            return;
        try
        {
            if (pending_stats && pending_stats->wait_for(std::chrono::seconds(0)) == std::future_status::ready)
            {
                for (const auto& entry : pending_stats->get())
                {
                    if (const auto* s = std::get_if<livekit::RtcOutboundRtpStats>(&entry.stats))
                        logger->debug(
                            "LiveKit outbound track={} target_bps={} frames={} keyframes={} bytes={} packets={} packet_delay_s={} nack={} pli={} limitation={}",
                            config.track, s->outbound.target_bitrate, s->outbound.frames_sent,
                            s->outbound.key_frames_encoded, s->sent.bytes_sent, s->sent.packets_sent,
                            s->outbound.total_packet_send_delay, s->outbound.nack_count, s->outbound.pli_count,
                            static_cast<int>(s->outbound.quality_limitation_reason));
                    if (const auto* s = std::get_if<livekit::RtcRemoteInboundRtpStats>(&entry.stats))
                        logger->debug("LiveKit remote track={} lost={} fraction_lost={} rtt_s={}", config.track,
                                      s->received.packets_lost, s->remote_inbound.fraction_lost,
                                      s->remote_inbound.round_trip_time);
                    if (const auto* s = std::get_if<livekit::RtcCandidatePairStats>(&entry.stats))
                        logger->debug("LiveKit path track={} available_outgoing_bps={}", config.track,
                                      s->candidate_pair.available_outgoing_bitrate);
                }
                pending_stats.reset();
            }
            const auto now = std::chrono::steady_clock::now();
            if (!pending_stats && now - last_stats >= std::chrono::seconds(5))
            {
                pending_stats = track->getStats();
                last_stats = now;
            }
        }
        catch (const std::exception& e)
        {
            pending_stats.reset();
            last_stats = std::chrono::steady_clock::now();
            logger->debug("LiveKit publisher statistics unavailable: {}", e.what());
        }
    }
    mt::VideoConfig config;
    std::shared_ptr<VideoRoom> connection;
    std::shared_ptr<livekit::EncodedVideoSource> source;
    std::shared_ptr<livekit::LocalVideoTrack> track;
    std::optional<std::future<std::vector<livekit::RtcStats>>> pending_stats;
    std::chrono::steady_clock::time_point last_stats = std::chrono::steady_clock::now();
};
class Subscriber final : public mt::Subscriber
{
public:
    Subscriber(std::shared_ptr<VideoRoom> connection, const std::string& publisher, const std::string& track, bool gpu)
        : connection(std::move(connection)), gpu(gpu)
    {
        if (publisher.empty() || track.empty())
            throw std::invalid_argument("Select a publisher and track");
        selection = this->connection->select(publisher, track);
    }
    ~Subscriber() override
    {
        reader.reset();
        connection->release(selection);
    }
    std::optional<mt::DecodedFrame> take() override
    {
        if (!reader)
            if (auto track = selection->selected())
                reader = std::make_unique<Reader>(track, gpu);
        if (!reader)
            return {};
        return reader->take();
    }

    bool finished() override
    {
        return connection->finished() || selection->finished() || (reader && reader->finished());
    }
    mt::ReceiveStats stats() override
    {
        mt::ReceiveStats result;
        if (reader)
        {
            auto counts = reader->counts();
            result.received = counts.first;
            result.overwritten = counts.second;
            if (!stats_requested)
            {
                pending = selection->selected()->getStats();
                stats_requested = true;
            }
        }
        if (pending && pending->wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        {
            for (const auto& entry : pending->get())
                if (const auto* inbound = std::get_if<livekit::RtcInboundRtpStats>(&entry.stats))
                    decoder = inbound->inbound.decoder_implementation;
            pending.reset();
        }
        result.decoder = decoder;
        return result;
    }

private:
    std::shared_ptr<VideoRoom> connection;
    std::shared_ptr<Selection> selection;
    bool gpu;
    std::unique_ptr<Reader> reader;
    bool stats_requested = false;
    std::string decoder;
    std::optional<std::future<std::vector<livekit::RtcStats>>> pending;
};
class Messages final : public mt::MessageSession
{
public:
    Messages(std::shared_ptr<VideoRoom> room_connection, const mt::MessageConfig& config)
        : connection(std::move(room_connection)), inbox(connection->messages(config)), config(config)
    {
    }
    ~Messages() override
    {
        connection->remove_messages(inbox);
    }
    void send(const std::vector<std::uint8_t>& payload, mt::Delivery delivery) override
    {
        mt::validate_payload(payload, delivery);
        if (connection->room.connectionState() != livekit::ConnectionState::Connected)
            throw std::runtime_error("LiveKit message room is not connected");
        auto participant = connection->room.localParticipant().lock();
        if (!participant)
            throw std::runtime_error("No local message participant");
        participant->publishData(payload, delivery == mt::Delivery::Reliable, { config.peer }, config.topic);
    }
    std::optional<mt::Message> take() override
    {
        return inbox->take();
    }
    mt::MessageStats stats() override
    {
        return inbox->stats();
    }
    bool finished() override
    {
        return connection->finished();
    }

private:
    std::shared_ptr<VideoRoom> connection;
    std::shared_ptr<mt::MessageInbox> inbox;
    mt::MessageConfig config;
};
class Transport final : public mt::Transport
{
public:
    std::unique_ptr<mt::MessageSession> messages(const mt::Connection& c, const mt::MessageConfig& config) override
    {
        return std::make_unique<Messages>(video_room(c), config);
    }
    std::unique_ptr<mt::Publisher> publisher(const mt::Connection& c, const mt::VideoConfig& v) override
    {
        if (v.codec != mt::VideoCodec::H264)
            throw std::invalid_argument("This LiveKit provider currently supports H.264 only; use TCP for HEVC/AV1");
        if (v.track.empty() || !v.width || !v.height || v.width > 8192 || v.height > 8192 || !v.fps || v.fps > 120 ||
            !v.bitrate_bps)
            throw std::invalid_argument("Invalid H.264 video configuration");
        return std::make_unique<Publisher>(video_room(c), v);
    }
    std::unique_ptr<mt::Subscriber> subscriber(const mt::Connection& c, const std::string& p, const std::string& t) override
    {
        if (p.empty() || t.empty())
            throw std::invalid_argument("Select a publisher and track");
        return std::make_unique<Subscriber>(video_room(c), p, t, c.gpu_decode);
    }

private:
    std::shared_ptr<VideoRoom> video_room(const mt::Connection& c)
    {
        if (c.immediate_playout)
            throw std::runtime_error("Immediate playout is not supported by the stock C++ receive provider");
        std::lock_guard lock(mutex);
        const auto key = std::make_pair(c.url, c.token);
        for (auto it = rooms.begin(); it != rooms.end();)
            if (it->second.expired())
                it = rooms.erase(it);
            else
                ++it;
        auto& entry = rooms[key];
        if (auto existing = entry.lock(); existing && !existing->finished())
            return existing;
        auto created = std::make_shared<VideoRoom>(c);
        entry = created;
        return created;
    }
    SdkLease sdk;
    std::mutex mutex;
    std::map<std::pair<std::string, std::string>, std::weak_ptr<VideoRoom>> rooms;
};
}
extern "C" const isaaccapture::media_transport::PluginApi* isaac_media_transport_plugin_v5()
{
    static const isaaccapture::media_transport::PluginApi api{ 5, []() -> mt::Transport* { return new Transport; },
                                                               [](mt::Transport* p) { delete p; } };
    return &api;
}

extern "C" const mt::ProviderCapabilities* isaac_media_transport_capabilities_v1()
{
    static const mt::ProviderCapabilities capabilities{
        1, sizeof(mt::ProviderCapabilities),
        mt::Capability::H264Publish | mt::Capability::HostRgbaReceive | mt::Capability::ReliableMessages |
            mt::Capability::LossyMessages | mt::Capability::VideoTimingPublish | mt::Capability::VideoTimingReceive
    };
    return &capabilities;
}
