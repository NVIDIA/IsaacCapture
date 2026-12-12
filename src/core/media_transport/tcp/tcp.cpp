// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_transport/provider.hpp"
#include "wire.hpp"

#include <arpa/inet.h>
#include <media_codec/decoder.hpp>
#include <media_profiling/video_timing.hpp>

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <deque>
#include <map>
#include <thread>
namespace isaaccapture::media_transport
{
namespace
{
namespace w = tcp_wire;
using namespace std::chrono_literals;
using Socket = std::shared_ptr<core::TcpSocket>;
struct Address
{
    core::Endpoint endpoint;
    std::string identity;
    bool listen = false;
};
void name(const std::string& value, std::size_t max)
{
    if (value.empty() || value.size() > max || value.find('\0') != std::string::npos)
        throw std::invalid_argument("Invalid TCP identity or channel name");
}
Address address(const Connection& c)
{
    if (!c.token.empty())
        throw std::invalid_argument("TCP baseline does not use tokens or provide authentication");
    Address a;
    std::string rest;
    if (c.url.starts_with("tcp-listen://"))
    {
        a.listen = true;
        rest = c.url.substr(13);
    }
    else if (c.url.starts_with("tcp://"))
        rest = c.url.substr(6);
    else
        throw std::invalid_argument("Built-in transport requires tcp:// or tcp-listen:// (or select --transport-plugin)");
    const auto slash = rest.find('/');
    if (slash == std::string::npos)
        throw std::invalid_argument("TCP URL requires /local-identity");
    a.identity = rest.substr(slash + 1);
    name(a.identity, 256);
    rest.resize(slash);
    const auto colon = rest.rfind(':');
    if (colon == std::string::npos)
        throw std::invalid_argument("TCP URL requires a port");
    const auto port = rest.substr(colon + 1);
    a.endpoint.host = rest.substr(0, colon);
    unsigned n = 0;
    const auto [end, ec] = std::from_chars(port.data(), port.data() + port.size(), n);
    if (ec != std::errc{} || end != port.data() + port.size() || n == 0 || n > 65535)
        throw std::invalid_argument("Invalid TCP port");
    a.endpoint.port = static_cast<std::uint16_t>(n);
    std::array<unsigned char, 16> ip{};
    if (a.endpoint.host.size() > 2 && a.endpoint.host.front() == '[' && a.endpoint.host.back() == ']')
        a.endpoint.host = a.endpoint.host.substr(1, a.endpoint.host.size() - 2);
    if (inet_pton(AF_INET, a.endpoint.host.c_str(), ip.data()) != 1 &&
        inet_pton(AF_INET6, a.endpoint.host.c_str(), ip.data()) != 1)
        throw std::invalid_argument("Use a numeric IPv4 or bracketed IPv6 address for bounded TCP connection setup");
    const int family = inet_pton(AF_INET, a.endpoint.host.c_str(), ip.data()) == 1 ? AF_INET : AF_INET6;
    if (family == AF_INET6)
        inet_pton(AF_INET6, a.endpoint.host.c_str(), ip.data());
    std::array<char, INET6_ADDRSTRLEN> canonical{};
    if (!inet_ntop(family, ip.data(), canonical.data(), canonical.size()))
        throw std::runtime_error("Cannot normalize TCP endpoint");
    a.endpoint.host = canonical.data();
    return a;
}
struct Lane
{
    virtual ~Lane() = default;
    virtual bool attach(Socket) = 0;
};
struct Hub
{
    core::TcpSocket listener;
    std::string identity;
    std::mutex mutex;
    std::map<std::string, std::weak_ptr<Lane>> lanes;
    std::string error;
    std::jthread worker;
    explicit Hub(const Address& a) : listener(core::TcpSocket::listen(a.endpoint, 16)), identity(a.identity)
    {
        worker = std::jthread(
            [this](std::stop_token stop)
            {
                struct Pending
                {
                    std::shared_ptr<std::atomic<bool>> done;
                    std::jthread thread;
                };
                std::vector<Pending> pending;
                try
                {
                    while (!stop.stop_requested())
                    {
                        std::erase_if(pending, [](const Pending& p) { return p.done->load(); });
                        core::TcpSocket incoming;
                        try
                        {
                            incoming = listener.accept(100ms);
                        }
                        catch (const core::TransientAcceptError&)
                        {
                            std::this_thread::sleep_for(100ms);
                            continue;
                        }
                        if (!incoming.valid())
                            continue;
                        if (pending.size() >= 16)
                            continue;
                        auto socket = std::make_shared<core::TcpSocket>(std::move(incoming));
                        auto done = std::make_shared<std::atomic<bool>>(false);
                        pending.push_back(
                            { done, std::jthread(
                                        [this, socket, done]
                                        {
                                            struct Completion
                                            {
                                                std::shared_ptr<std::atomic<bool>> done;
                                                ~Completion()
                                                {
                                                    *done = true;
                                                }
                                            } completion{ done };
                                            try
                                            {
                                                auto hello = w::receive(*socket, w::Hello, 1024, 500ms, nullptr,
                                                                        std::chrono::steady_clock::now() + 2s);
                                                if (!hello)
                                                    return;
                                                w::Reader r{ *hello };
                                                const auto kind = r.get(1);
                                                auto remote = r.text(256), target = r.text(256), channel = r.text(256);
                                                r.end();
                                                if (target != identity || (kind != 1 && kind != 2 && kind != 3))
                                                    return;
                                                const auto key = kind == 3 ? "s:" + channel :
                                                                 kind == 1 ? "v:" + channel :
                                                                             "m:" + std::to_string(remote.size()) +
                                                                                 ":" + remote + channel;
                                                std::shared_ptr<Lane> lane;
                                                {
                                                    std::lock_guard guard(mutex);
                                                    auto it = lanes.find(key);
                                                    if (it != lanes.end())
                                                        lane = it->second.lock();
                                                }
                                                if (lane)
                                                    lane->attach(socket);
                                            }
                                            catch (const std::exception&)
                                            {
                                                socket->shutdown();
                                            }
                                        }) });
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard guard(mutex);
                    error = e.what();
                }
            });
    }
    ~Hub()
    {
        worker.request_stop();
        listener.shutdown();
        if (worker.joinable())
            worker.join();
    }
    void add(const std::string& key, const std::shared_ptr<Lane>& lane)
    {
        std::lock_guard guard(mutex);
        if (!error.empty())
            throw std::runtime_error(error);
        std::erase_if(lanes, [](const auto& item) { return item.second.expired(); });
        if (lanes.size() >= 32)
            throw std::runtime_error("TCP listener channel limit reached");
        if (!lanes[key].expired())
            throw std::runtime_error("TCP channel already registered");
        lanes[key] = lane;
    }
};
w::Bytes stream_format(const StreamFormat& f)
{
    w::Bytes b;
    w::text(b, f.media_type);
    w::text(b, f.encoding);
    w::put(b, f.sample_rate);
    w::put(b, f.channels);
    return b;
}
Socket connect(const Address& a,
               unsigned kind,
               const std::string& peer,
               const std::string& channel,
               const StreamFormat* format = nullptr,
               VideoCodec* codec = nullptr)
{
    name(peer, 256);
    name(channel, 256);
    auto s = std::make_shared<core::TcpSocket>(core::TcpSocket::connect(a.endpoint, 3s));
    w::Bytes hello;
    w::put(hello, kind, 1);
    w::text(hello, a.identity);
    w::text(hello, peer);
    w::text(hello, channel);
    if (!w::send(*s, w::Hello, hello))
        throw std::runtime_error("TCP handshake send failed");
    auto ack = w::receive(*s, w::Ack, format ? 1024 : codec ? 1 : 0, 3s);
    if (!ack)
        throw std::runtime_error("TCP handshake timed out; start the matching publisher/message listener first");
    if (codec)
    {
        w::Reader r{ *ack };
        *codec = static_cast<VideoCodec>(r.get(1));
        codec_name(*codec); // Validate the announced codec before constructing a decoder.
        r.end();
    }
    if (format && *ack != stream_format(*format))
        throw std::runtime_error("Continuous stream format mismatch");
    if (format && (!w::send(*s, w::Ack, {}) || !w::receive(*s, w::Ack, 0, 3s)))
        throw std::runtime_error("Stream format confirmation failed");
    return s;
}
struct VideoLane final : Lane
{
    std::mutex mutex;
    std::condition_variable cv;
    Socket socket;
    std::deque<EncodedFrame> queue;
    bool key_requested = true, waiting_key = true;
    std::string error;
    std::jthread worker;
    VideoCodec codec;
    explicit VideoLane(VideoCodec c) : codec(c)
    {
        worker = std::jthread(
            [this](std::stop_token stop)
            {
                try
                {
                    while (!stop.stop_requested())
                    {
                        EncodedFrame frame;
                        Socket peer;
                        {
                            std::unique_lock lock(mutex);
                            cv.wait_for(lock, 100ms, [&] { return stop.stop_requested() || !queue.empty(); });
                            if (stop.stop_requested())
                                break;
                            if (queue.empty())
                                continue;
                            frame = std::move(queue.front());
                            queue.pop_front();
                            peer = socket;
                        }
                        if (!peer)
                            continue;
                        w::Bytes data;
                        w::put(data, frame.timestamp_us, 8);
                        w::put(data, frame.frame_id);
                        w::put(data, frame.keyframe, 1);
                        const auto marks = frame.timing ? timing::pack(*frame.timing) : w::Bytes{};
                        w::put(data, marks.size(), 1);
                        data.insert(data.end(), marks.begin(), marks.end());
                        data.insert(data.end(), frame.data.begin(), frame.data.end());
                        if (!w::send(*peer, w::Video, data))
                        {
                            peer->shutdown();
                            std::lock_guard lock(mutex);
                            if (socket == peer)
                            {
                                socket.reset();
                                queue.clear();
                                waiting_key = true;
                                key_requested = true;
                            }
                        }
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard lock(mutex);
                    error = e.what();
                    if (socket)
                        socket->shutdown();
                    queue.clear();
                }
            });
    }
    ~VideoLane() override
    {
        worker.request_stop();
        cv.notify_all();
        if (worker.joinable())
            worker.join();
        if (socket)
        {
            try
            {
                w::send(*socket, w::EndVideo, {});
            }
            catch (...)
            {
            }
            socket->shutdown();
        }
    }
    bool attach(Socket peer) override
    {
        std::lock_guard lock(mutex);
        if (!error.empty())
            return false;
        // A replacement viewer supersedes the previous subscriber on this track.
        if (!w::send(*peer, w::Ack, { static_cast<std::uint8_t>(codec) }))
            return false;
        if (socket)
            socket->shutdown();
        socket = std::move(peer);
        queue.clear();
        waiting_key = true;
        key_requested = true;
        return true;
    }
};
class TcpPublisher final : public Publisher
{
    std::shared_ptr<Hub> hub;
    std::shared_ptr<VideoLane> lane;

public:
    TcpPublisher(std::shared_ptr<Hub> h, const VideoConfig& v)
        : hub(std::move(h)), lane(std::make_shared<VideoLane>(v.codec))
    {
        name(v.track, 256);
        hub->add("v:" + v.track, lane);
    }
    Feedback feedback() override
    {
        std::lock_guard lock(lane->mutex);
        if (!lane->error.empty())
            throw std::runtime_error(lane->error);
        const bool request = lane->key_requested;
        lane->key_requested = false;
        return { request, {} };
    }
    bool publish(EncodedFrame frame) override
    {
        if (frame.data.empty() || frame.data.size() > w::max_frame)
            throw std::invalid_argument("Invalid TCP encoded frame size");
        if (frame.timing)
            frame.timing->sender_ns[5] = timing::now();
        std::lock_guard lock(lane->mutex);
        if (!lane->error.empty())
            throw std::runtime_error(lane->error);
        if (!lane->socket)
            return true;
        // Drop a whole dependency chain on overload; never send later P frames
        // after dropping their reference. The next encoder feedback requests an IDR.
        if (lane->queue.size() == 2)
        {
            lane->queue.clear();
            lane->waiting_key = true;
            lane->key_requested = true;
        }
        if (lane->waiting_key && !frame.keyframe)
            return false;
        lane->waiting_key = false;
        lane->queue.push_back(std::move(frame));
        lane->cv.notify_one();
        return true;
    }
};
class TcpSubscriber final : public Subscriber
{
    VideoCodec codec = VideoCodec::H264;
    Socket socket;
    std::mutex mutex;
    std::optional<DecodedFrame> latest;
    ReceiveStats counts;
    bool ended = false;
    std::string error;
    std::jthread worker;

public:
    TcpSubscriber(const Address& a, const std::string& peer, const std::string& track, bool gpu)
        : socket(connect(a, 1, peer, track, nullptr, &codec))
    {
        counts.decoder = std::string(gpu ? "TCP + NVDEC CUDA NV12 " : "TCP + FFmpeg CPU ") + codec_name(codec);
        worker = std::jthread(
            [this, gpu](std::stop_token stop)
            {
                try
                {
                    EncodedDecoder decoder(gpu, codec);
                    while (!stop.stop_requested())
                    {
                        bool complete = false;
                        auto data = w::receive(*socket, w::Video, w::max_frame + 74, 100ms, &complete);
                        if (complete)
                        {
                            std::lock_guard lock(mutex);
                            ended = true;
                            break;
                        }
                        if (!data)
                            continue;
                        const auto arrival = timing::now();
                        w::Reader r{ *data };
                        const auto timestamp = r.get(8);
                        const auto id = r.get();
                        const auto key = r.get(1);
                        const auto size = r.get(1);
                        if (key > 1 || r.bytes.size() <= size)
                            throw std::runtime_error("Invalid TCP video metadata");
                        w::Bytes marks(r.bytes.begin(), r.bytes.begin() + size);
                        r.bytes = r.bytes.subspan(size);
                        if (size && !timing::unpack(marks))
                            marks.clear();
                        EncodedEvent event;
                        event.encoded_payload.assign(r.bytes.begin(), r.bytes.end());
                        event.encoded_keyframe = key;
                        event.native_available_ns = arrival;
                        event.metadata = EncodedMetadata{ static_cast<std::uint32_t>(id), timestamp, marks };
                        auto begin = timing::now();
                        DecodedFrame frame;
                        if (!decoder.decode(event, begin, frame))
                            continue;
                        frame.transport_available_ns = event.native_available_ns;
                        frame.decode_begin_ns = begin;
                        frame.decode_ready_ns = timing::now();
                        frame.frame_id = event.metadata->frame_id;
                        frame.sender_timestamp_us = event.metadata->user_timestamp_us;
                        frame.timing = timing::unpack(*event.metadata->user_data);
                        std::lock_guard lock(mutex);
                        ++counts.received;
                        if (latest)
                            ++counts.overwritten;
                        latest = std::move(frame);
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard lock(mutex);
                    error = e.what();
                    ended = true;
                    socket->shutdown();
                }
            });
    }
    ~TcpSubscriber() override
    {
        worker.request_stop();
        socket->shutdown();
        if (worker.joinable())
            worker.join();
    }
    std::optional<DecodedFrame> take() override
    {
        std::lock_guard lock(mutex);
        if (latest)
        {
            auto f = std::move(latest);
            latest.reset();
            return f;
        }
        if (!error.empty())
            throw std::runtime_error(error);
        return {};
    }
    bool finished() override
    {
        std::lock_guard lock(mutex);
        return ended;
    }
    ReceiveStats stats() override
    {
        std::lock_guard lock(mutex);
        return counts;
    }
};
struct MessageLane final : Lane
{
    MessageConfig config;
    MessageInbox inbox;
    std::mutex mutex;
    Socket socket;
    std::string error;
    bool ended = false, connected = false;
    std::jthread worker;
    explicit MessageLane(MessageConfig c) : config(std::move(c)), inbox(config)
    {
        worker = std::jthread(
            [this](std::stop_token stop)
            {
                try
                {
                    while (!stop.stop_requested())
                    {
                        Socket peer;
                        {
                            std::lock_guard lock(mutex);
                            peer = socket;
                        }
                        if (!peer)
                        {
                            std::this_thread::sleep_for(10ms);
                            continue;
                        }
                        auto incoming = w::receive(*peer, w::Message, max_message_bytes, 10ms);
                        if (incoming)
                        {
                            validate_payload(*incoming, Delivery::Reliable);
                            inbox.push(config.peer, config.topic, *incoming, Delivery::Reliable);
                        }
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard lock(mutex);
                    error = e.what();
                    ended = true;
                    if (socket)
                        socket->shutdown();
                }
            });
    }
    ~MessageLane() override
    {
        worker.request_stop();
        {
            std::lock_guard lock(mutex);
            if (socket)
                socket->shutdown();
        }
        if (worker.joinable())
            worker.join();
    }
    bool attach(Socket peer) override
    {
        std::lock_guard lock(mutex);
        if (connected)
            return false;
        if (!w::send(*peer, w::Ack, {}))
            return false;
        socket = std::move(peer);
        connected = true;
        return true;
    }
};
class TcpMessages final : public MessageSession
{
    std::shared_ptr<Hub> hub;
    std::shared_ptr<MessageLane> lane;

public:
    TcpMessages(std::shared_ptr<Hub> h, const Address& a, const MessageConfig& c)
        : hub(std::move(h)), lane(std::make_shared<MessageLane>(c))
    {
        if (hub)
            hub->add("m:" + std::to_string(c.peer.size()) + ":" + c.peer + c.topic, lane);
        else
        {
            auto peer = connect(a, 2, c.peer, c.topic);
            std::lock_guard lock(lane->mutex);
            lane->socket = std::move(peer);
            lane->connected = true;
        }
    }
    void send(const std::vector<std::uint8_t>& bytes, Delivery delivery) override
    {
        validate_payload(bytes, delivery);
        if (delivery != Delivery::Reliable)
            throw std::invalid_argument("TCP baseline supports reliable messages only");
        std::lock_guard lock(lane->mutex);
        if (!lane->error.empty())
            throw std::runtime_error(lane->error);
        if (!lane->socket)
            throw std::runtime_error("TCP message peer is not connected");
        if (!w::send(*lane->socket, w::Message, bytes))
            throw std::runtime_error("TCP message send failed");
    }
    std::optional<Message> take() override
    {
        auto item = lane->inbox.take();
        if (item)
            return item;
        std::lock_guard lock(lane->mutex);
        if (auto final = lane->inbox.take())
            return final;
        if (!lane->error.empty())
            throw std::runtime_error(lane->error);
        return {};
    }
    MessageStats stats() override
    {
        return lane->inbox.stats();
    }
    bool finished() override
    {
        std::lock_guard lock(lane->mutex);
        return lane->ended;
    }
};
// Sample blocks are independent. Unlike H.264, dropping a block needs no IDR recovery.
struct StreamQueue
{
    StreamConfig config;
    std::deque<StreamBlock> blocks;
    StreamStats counts;
    explicit StreamQueue(StreamConfig c) : config(std::move(c))
    {
        validate_stream_config(config);
    }
    bool push(StreamBlock b)
    {
        if (b.data.size() > config.max_queue_bytes)
        {
            ++counts.dropped;
            return false;
        }
        while (blocks.size() >= config.capacity || counts.queued_bytes + b.data.size() > config.max_queue_bytes)
        {
            if (config.overflow == StreamOverflow::RejectNewest)
            {
                ++counts.dropped;
                return false;
            }
            counts.queued_bytes -= blocks.front().data.size();
            blocks.pop_front();
            counts.queued = blocks.size();
            ++counts.dropped;
        }
        const auto bytes = b.data.size();
        blocks.push_back(std::move(b));
        counts.queued_bytes += bytes;
        ++counts.accepted;
        counts.queued = blocks.size();
        return true;
    }
    StreamBlock pop()
    {
        auto b = std::move(blocks.front());
        blocks.pop_front();
        counts.queued_bytes -= b.data.size();
        counts.queued = blocks.size();
        return b;
    }
};
struct StreamLane final : Lane
{
    std::mutex mutex;
    std::condition_variable cv;
    StreamQueue queue;
    Socket socket;
    bool connected = false, closing = false, ended = false;
    std::string error;
    std::optional<std::uint64_t> previous;
    std::chrono::steady_clock::time_point deadline;
    std::jthread worker;
    explicit StreamLane(StreamConfig c) : queue(std::move(c))
    {
        worker = std::jthread(
            [this](std::stop_token stop)
            {
                try
                {
                    while (!stop.stop_requested())
                    {
                        Socket peer;
                        std::optional<StreamBlock> block;
                        bool end = false;
                        {
                            std::unique_lock lock(mutex);
                            cv.wait_for(
                                lock, 100ms, [&] { return stop.stop_requested() || closing || !queue.blocks.empty(); });
                            if (stop.stop_requested())
                                return;
                            if (closing && std::chrono::steady_clock::now() > deadline)
                                throw std::runtime_error("Stream drain timed out");
                            peer = socket;
                            if (!queue.blocks.empty())
                                block = queue.pop();
                            else if (closing)
                                end = true;
                        }
                        if (end)
                        {
                            if (peer && !w::send(*peer, w::Stream, {}))
                                throw std::runtime_error("Stream end send failed");
                            std::lock_guard lock(mutex);
                            ended = true;
                            return;
                        }
                        if (!block)
                            continue;
                        w::Bytes data;
                        w::put(data, block->sequence, 8);
                        w::put(data, block->capture_ns, 8);
                        w::put(data, block->duration_ns, 8);
                        w::put(data, block->clock_id, 8);
                        w::put(data, block->publish_ns, 8);
                        w::put(data, block->sample_count);
                        data.insert(data.end(), block->data.begin(), block->data.end());
                        if (!peer || !w::send(*peer, w::Stream, data))
                            throw std::runtime_error("Continuous stream disconnected or stalled");
                        std::lock_guard lock(mutex);
                        ++queue.counts.transferred;
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard lock(mutex);
                    error = e.what();
                    ended = true;
                    if (socket)
                        socket->shutdown();
                }
            });
    }
    ~StreamLane() override
    {
        worker.request_stop();
        cv.notify_all();
        {
            std::lock_guard lock(mutex);
            if (socket)
                socket->shutdown();
        }
        if (worker.joinable())
            worker.join();
    }
    bool attach(Socket peer) override
    {
        {
            std::lock_guard lock(mutex);
            if (connected || closing || ended)
                return false;
        }
        // Negotiate the format outside the publication mutex; an unresponsive peer must not stall capture.
        if (!w::send(*peer, w::Ack, stream_format(queue.config.format)))
            return false;
        if (!w::receive(*peer, w::Ack, 0, 500ms))
            return false;
        std::lock_guard lock(mutex);
        if (closing || ended)
            return false;
        // Complete readiness while holding the lock: a successful subscribe must
        // not race the first publication. This tiny ACK precedes all stream bytes.
        if (!w::send(*peer, w::Ack, {}))
            return false;
        socket = std::move(peer);
        connected = true;
        return true;
    }
};
class TcpStreamPublisher final : public StreamPublisher
{
    std::shared_ptr<Hub> hub;
    std::shared_ptr<StreamLane> lane;

public:
    TcpStreamPublisher(std::shared_ptr<Hub> h, const StreamConfig& c)
        : hub(std::move(h)), lane(std::make_shared<StreamLane>(c))
    {
        hub->add("s:" + c.name, lane);
    }
    bool publish(StreamBlock b) override
    {
        validate_stream_block(b);
        b.publish_ns = timing::now();
        b.receive_ns = 0;
        if (b.capture_ns > b.publish_ns)
            throw std::invalid_argument("Stream capture time is in the future");
        std::lock_guard lock(lane->mutex);
        if (!lane->error.empty())
            throw std::runtime_error(lane->error);
        if (lane->closing)
            throw std::runtime_error("Continuous stream is closed");
        if (lane->previous && b.sequence <= *lane->previous)
            throw std::invalid_argument("Stream sequence must increase");
        const auto sequence = b.sequence;
        if (!lane->socket)
        {
            ++lane->queue.counts.dropped;
            return false;
        }
        const bool accepted = lane->queue.push(std::move(b));
        if (accepted)
            lane->previous = sequence;
        lane->cv.notify_one();
        return accepted;
    }
    void close() override
    {
        std::lock_guard lock(lane->mutex);
        if (!lane->closing)
        {
            lane->closing = true;
            lane->deadline = std::chrono::steady_clock::now() + 3s;
            lane->cv.notify_one();
        }
    }
    bool finished() override
    {
        std::lock_guard lock(lane->mutex);
        if (!lane->error.empty())
            throw std::runtime_error(lane->error);
        return lane->ended;
    }
    StreamStats stats() override
    {
        std::lock_guard lock(lane->mutex);
        return lane->queue.counts;
    }
};
class TcpStreamSubscriber final : public StreamSubscriber
{
    Socket socket;
    std::mutex mutex;
    StreamQueue queue;
    bool ended = false;
    std::string error;
    std::jthread worker;

public:
    TcpStreamSubscriber(const Address& a, const std::string& peer, const StreamConfig& c)
        : socket(connect(a, 3, peer, c.name, &c.format)), queue(c)
    {
        worker = std::jthread(
            [this](std::stop_token stop)
            {
                try
                {
                    std::optional<std::uint64_t> previous;
                    while (!stop.stop_requested())
                    {
                        auto data = w::receive(*socket, w::Stream, max_stream_block_bytes + 44);
                        if (!data)
                            continue;
                        if (data->empty())
                        {
                            std::lock_guard lock(mutex);
                            ended = true;
                            return;
                        }
                        StreamBlock b;
                        b.receive_ns = timing::now();
                        w::Reader r{ *data };
                        b.sequence = r.get(8);
                        b.capture_ns = r.get(8);
                        b.duration_ns = r.get(8);
                        b.clock_id = r.get(8);
                        b.publish_ns = r.get(8);
                        b.sample_count = r.get();
                        b.data.assign(r.bytes.begin(), r.bytes.end());
                        validate_stream_block(b);
                        if (b.publish_ns < b.capture_ns || (previous && b.sequence <= *previous))
                            throw std::runtime_error("Invalid continuous stream timing or sequence");
                        std::lock_guard lock(mutex);
                        if (previous)
                            queue.counts.sequence_gaps += b.sequence - *previous - 1;
                        previous = b.sequence;
                        ++queue.counts.transferred;
                        queue.push(std::move(b));
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard lock(mutex);
                    error = e.what();
                    ended = true;
                }
            });
    }
    ~TcpStreamSubscriber() override
    {
        worker.request_stop();
        socket->shutdown();
        if (worker.joinable())
            worker.join();
    }
    std::optional<StreamBlock> take() override
    {
        std::lock_guard lock(mutex);
        if (!queue.blocks.empty())
            return queue.pop();
        if (!error.empty())
            throw std::runtime_error(error);
        return {};
    }
    bool finished() override
    {
        std::lock_guard lock(mutex);
        // EOS must not hide blocks already admitted to the application queue.
        return ended && queue.blocks.empty();
    }
    StreamStats stats() override
    {
        std::lock_guard lock(mutex);
        return queue.counts;
    }
};
class TcpTransport final : public Transport, public ContinuousTransport
{
    std::mutex mutex;
    std::map<std::string, std::weak_ptr<Hub>> hubs;
    std::shared_ptr<Hub> hub(const Connection&, const Address& a)
    {
        std::lock_guard lock(mutex);
        std::erase_if(hubs, [](const auto& e) { return e.second.expired(); });
        auto& entry = hubs[a.endpoint.host + ":" + std::to_string(a.endpoint.port) + "/" + a.identity];
        auto h = entry.lock();
        if (!h)
        {
            h = std::make_shared<Hub>(a);
            entry = h;
        }
        return h;
    }

public:
    std::unique_ptr<StreamPublisher> stream_publisher(const Connection& c, const StreamConfig& config) override
    {
        validate_stream_config(config);
        auto a = address(c);
        if (!a.listen)
            throw std::invalid_argument("Stream publisher requires tcp-listen://");
        return std::make_unique<TcpStreamPublisher>(hub(c, a), config);
    }
    std::unique_ptr<StreamSubscriber> stream_subscriber(const Connection& c,
                                                        const std::string& peer,
                                                        const StreamConfig& config) override
    {
        validate_stream_config(config);
        auto a = address(c);
        if (a.listen)
            throw std::invalid_argument("Stream subscriber requires tcp://");
        return std::make_unique<TcpStreamSubscriber>(a, peer, config);
    }
    std::unique_ptr<Publisher> publisher(const Connection& c, const VideoConfig& v) override
    {
        auto a = address(c);
        if (!a.listen)
            throw std::invalid_argument("TCP publisher requires tcp-listen://");
        if (!v.width || !v.height || v.width > 8192 || v.height > 8192 || !v.fps)
            throw std::invalid_argument("Invalid TCP video configuration");
        codec_name(v.codec);
        return std::make_unique<TcpPublisher>(hub(c, a), v);
    }
    std::unique_ptr<Subscriber> subscriber(const Connection& c, const std::string& p, const std::string& t) override
    {
        auto a = address(c);
        if (a.listen)
            throw std::invalid_argument("TCP subscriber requires tcp://");
        if (c.gpu_decode && !tcp_capabilities().supports(Capability::CudaNv12Receive))
            throw std::invalid_argument("CUDA decoding is not built");
        return std::make_unique<TcpSubscriber>(a, p, t, c.gpu_decode);
    }
    std::unique_ptr<MessageSession> messages(const Connection& c, const MessageConfig& m) override
    {
        auto a = address(c);
        return std::make_unique<TcpMessages>(a.listen ? hub(c, a) : nullptr, a, m);
    }
};
}
std::unique_ptr<Transport> make_tcp_transport()
{
    return std::make_unique<TcpTransport>();
}
ProviderCapabilities tcp_capabilities()
{
    return { 1, sizeof(ProviderCapabilities),
             Capability::H264Publish | Capability::HevcPublish | Capability::Av1Publish | Capability::HostRgbaReceive |
                 Capability::ReliableMessages | Capability::VideoTimingPublish | Capability::VideoTimingReceive |
                 Capability::ImmediatePlayout | Capability::ContinuousPublish | Capability::ContinuousReceive
#ifdef MEDIA_BRIDGE_GPU
                 | Capability::CudaNv12Receive
#endif
    };
}
}
