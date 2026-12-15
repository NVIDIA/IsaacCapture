// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#include "inc/media_transport/transport.hpp"
#include "tcp/backend.hpp"
#include "tcp/wire.hpp"

#include <arpa/inet.h>

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <deque>
#include <map>
#include <thread>

namespace core::media_transport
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
    {
        throw std::invalid_argument("Invalid TCP identity or channel name");
    }
}

Address address(const Connection& c)
{
    if (!c.token.empty())
    {
        throw std::invalid_argument("TCP baseline does not use tokens or provide authentication");
    }

    Address a;
    std::string rest;
    if (c.url.starts_with("tcp-listen://"))
    {
        a.listen = true;
        rest = c.url.substr(13);
    }
    else if (c.url.starts_with("tcp://"))
    {
        rest = c.url.substr(6);
    }
    else
    {
        throw std::invalid_argument("Built-in transport requires tcp:// or tcp-listen://");
    }

    const auto slash = rest.find('/');
    if (slash == std::string::npos)
    {
        throw std::invalid_argument("TCP URL requires /local-identity");
    }

    a.identity = rest.substr(slash + 1);
    name(a.identity, 256);
    rest.resize(slash);
    const auto colon = rest.rfind(':');
    if (colon == std::string::npos)
    {
        throw std::invalid_argument("TCP URL requires a port");
    }

    const auto port = rest.substr(colon + 1);
    a.endpoint.host = rest.substr(0, colon);
    unsigned n = 0;
    const auto [end, ec] = std::from_chars(port.data(), port.data() + port.size(), n);
    if (ec != std::errc{} || end != port.data() + port.size() || n == 0 || n > 65535)
    {
        throw std::invalid_argument("Invalid TCP port");
    }

    a.endpoint.port = static_cast<std::uint16_t>(n);
    std::array<unsigned char, 16> ip{};
    if (a.endpoint.host.size() > 2 && a.endpoint.host.front() == '[' && a.endpoint.host.back() == ']')
    {
        a.endpoint.host = a.endpoint.host.substr(1, a.endpoint.host.size() - 2);
    }

    if (inet_pton(AF_INET, a.endpoint.host.c_str(), ip.data()) != 1 &&
        inet_pton(AF_INET6, a.endpoint.host.c_str(), ip.data()) != 1)
    {
        throw std::invalid_argument(
            "Use a numeric IPv4 or bracketed IPv6 address "
            "for bounded TCP connection setup");
    }

    const int family = inet_pton(AF_INET, a.endpoint.host.c_str(), ip.data()) == 1 ? AF_INET : AF_INET6;
    if (family == AF_INET6)
    {
        inet_pton(AF_INET6, a.endpoint.host.c_str(), ip.data());
    }

    std::array<char, INET6_ADDRSTRLEN> canonical{};
    if (!inet_ntop(family, ip.data(), canonical.data(), canonical.size()))
    {
        throw std::runtime_error("Cannot normalize TCP endpoint");
    }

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
                        {
                            continue;
                        }
                        if (pending.size() >= 16)
                        {
                            continue;
                        }
                        auto socket = std::make_shared<core::TcpSocket>(std::move(incoming));
                        auto done = std::make_shared<std::atomic<bool>>(false);
                        pending.push_back({ done, std::jthread(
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
                                                              auto hello =
                                                                  w::receive(*socket, w::Hello, 1024, 500ms, nullptr,
                                                                             std::chrono::steady_clock::now() + 2s);
                                                              if (!hello)
                                                              {
                                                                  return;
                                                              }
                                                              w::Reader r{ *hello };
                                                              const auto kind = r.get(1);
                                                              auto remote = r.text(256), target = r.text(256),
                                                                   channel = r.text(256);
                                                              r.end();
                                                              if (target != identity || kind != 1)
                                                              {
                                                                  return;
                                                              }
                                                              const auto key = channel;
                                                              std::shared_ptr<Lane> lane;
                                                              {
                                                                  std::lock_guard guard(mutex);
                                                                  auto it = lanes.find(key);
                                                                  if (it != lanes.end())
                                                                  {
                                                                      lane = it->second.lock();
                                                                  }
                                                              }
                                                              if (lane)
                                                              {
                                                                  lane->attach(socket);
                                                              }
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
        {
            worker.join();
        }
    }

    void add(const std::string& key, const std::shared_ptr<Lane>& lane)
    {
        std::lock_guard guard(mutex);
        if (!error.empty())
        {
            throw std::runtime_error(error);
        }
        std::erase_if(lanes, [](const auto& item) { return item.second.expired(); });
        if (lanes.size() >= 32)
        {
            throw std::runtime_error("TCP listener channel limit reached");
        }
        if (!lanes[key].expired())
        {
            throw std::runtime_error("TCP channel already registered");
        }
        lanes[key] = lane;
    }
};

w::Bytes encode_config(const VideoConfig& config)
{
    w::Bytes bytes;
    w::put(bytes, static_cast<unsigned>(config.codec), 1);
    w::put(bytes, config.width);
    w::put(bytes, config.height);
    w::put(bytes, config.fps);
    w::put(bytes, config.bitrate_bps);
    return bytes;
}

struct VideoLane final : Lane
{
    std::mutex mutex;
    std::condition_variable cv;
    Socket socket;
    std::deque<EncodedFrame> queue;
    std::vector<std::vector<std::uint8_t>> recycled;
    VideoConfig config;
    bool key_requested = true;
    bool waiting_key = true;
    std::jthread writer;
    std::jthread feedback_reader;

    explicit VideoLane(VideoConfig value) : config(std::move(value))
    {
        recycled.reserve(3);
        writer = std::jthread(
            [this](std::stop_token stop)
            {
                w::Bytes bytes;
                while (!stop.stop_requested())
                {
                    Socket peer;
                    EncodedFrame frame;
                    {
                        std::unique_lock lock(mutex);
                        cv.wait_for(lock, 100ms, [&] { return stop.stop_requested() || !queue.empty(); });
                        if (stop.stop_requested())
                        {
                            break;
                        }
                        if (queue.empty())
                        {
                            continue;
                        }
                        frame = std::move(queue.front());
                        queue.pop_front();
                        peer = socket;
                    }
                    if (!peer)
                    {
                        std::lock_guard lock(mutex);
                        recycle(std::move(frame.data));
                        continue;
                    }
                    try
                    {
                        bytes.clear();
                        bytes.reserve(25 + frame.data.size());
                        w::put(bytes, frame.capture_ns, 8);
                        w::put(bytes, frame.sequence, 8);
                        w::put(bytes, frame.generation, 8);
                        w::put(bytes, frame.keyframe, 1);
                        bytes.insert(bytes.end(), frame.data.begin(), frame.data.end());
                        if (!w::send(*peer, w::Video, bytes))
                        {
                            disconnect(peer);
                        }
                    }
                    catch (const std::exception&)
                    {
                        disconnect(peer);
                    }
                    std::lock_guard lock(mutex);
                    recycle(std::move(frame.data));
                }
            });
        feedback_reader = std::jthread(
            [this](std::stop_token stop)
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
                    try
                    {
                        if (w::receive(*peer, w::Keyframe, 0, 100ms))
                        {
                            std::lock_guard lock(mutex);
                            if (socket == peer)
                            {
                                key_requested = true;
                            }
                        }
                    }
                    catch (const std::exception&)
                    {
                        disconnect(peer);
                    }
                }
            });
    }

    // Called under mutex, only after all writes using the storage have finished.
    void recycle(std::vector<std::uint8_t> bytes)
    {
        if (recycled.size() < 3)
        {
            bytes.clear();
            recycled.push_back(std::move(bytes));
        }
    }

    void discard_queue()
    {
        for (auto& frame : queue)
        {
            recycle(std::move(frame.data));
        }
        queue.clear();
    }

    void disconnect(const Socket& peer)
    {
        peer->shutdown();
        std::lock_guard lock(mutex);
        if (socket == peer)
        {
            socket.reset();
            discard_queue();
            waiting_key = true;
            key_requested = true;
        }
    }

    ~VideoLane() override
    {
        writer.request_stop();
        feedback_reader.request_stop();
        cv.notify_all();
        {
            std::lock_guard lock(mutex);
            if (socket)
            {
                socket->shutdown();
            }
        }
        writer.join();
        feedback_reader.join();
    }

    bool attach(Socket peer) override
    {
        // A stalled handshake must not hold the publication mutex.
        if (!w::send(*peer, w::Ack, encode_config(config)))
        {
            return false;
        }
        std::lock_guard lock(mutex);
        if (socket)
        {
            socket->shutdown();
        }
        socket = std::move(peer);
        discard_queue();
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
    TcpPublisher(std::shared_ptr<Hub> h, const VideoConfig& config)
        : hub(std::move(h)), lane(std::make_shared<VideoLane>(config))
    {
        hub->add(config.track, lane);
    }

    Feedback feedback() override
    {
        std::lock_guard lock(lane->mutex);
        const bool requested = lane->key_requested;
        lane->key_requested = false;
        return { requested, std::nullopt };
    }

    bool publish(EncodedFrame&& frame) override
    {
        if (frame.data.empty() || frame.data.size() > w::max_frame)
        {
            throw std::invalid_argument("Invalid access unit size");
        }
        std::lock_guard lock(lane->mutex);
        if (!lane->socket)
        {
            return false;
        }
        if (lane->queue.size() >= 2)
        {
            lane->discard_queue();
            lane->waiting_key = true;
            lane->key_requested = true;
        }
        if (lane->waiting_key && !frame.keyframe)
        {
            return false;
        }
        lane->waiting_key = false;
        lane->queue.push_back(std::move(frame));
        if (!lane->recycled.empty())
        {
            frame.data = std::move(lane->recycled.back());
            lane->recycled.pop_back();
        }
        else
        {
            frame.data.clear();
        }
        lane->cv.notify_one();
        return true;
    }
};

class TcpSubscriber final : public Subscriber
{
    core::TcpSocket socket;
    VideoConfig video;
    bool failed = false;

public:
    TcpSubscriber(const Address& a, const std::string& peer, const std::string& track)
        : socket(core::TcpSocket::connect(a.endpoint, 3s))
    {
        name(peer, 256);
        name(track, 256);
        w::Bytes hello;
        w::put(hello, 1, 1);
        w::text(hello, a.identity);
        w::text(hello, peer);
        w::text(hello, track);
        if (!w::send(socket, w::Hello, hello))
        {
            throw std::runtime_error("TCP handshake send failed");
        }
        const auto reply = w::receive(socket, w::Ack, 17, 3s);
        if (!reply)
        {
            throw std::runtime_error("TCP track handshake timed out");
        }
        w::Reader r{ *reply };
        video.track = track;
        video.codec = static_cast<VideoCodec>(r.get(1));
        video.width = r.get();
        video.height = r.get();
        video.fps = r.get();
        video.bitrate_bps = r.get();
        r.end();
        validate_video_config(video);
    }

    const VideoConfig& config() const override
    {
        return video;
    }

    std::optional<EncodedFrame> next(std::chrono::milliseconds timeout) override
    {
        if (failed)
        {
            throw std::runtime_error("TCP video session has failed");
        }
        try
        {
            const auto bytes = w::receive(socket, w::Video, w::max_frame + 25, timeout);
            if (!bytes)
            {
                return std::nullopt;
            }
            w::Reader r{ *bytes };
            EncodedFrame frame;
            frame.capture_ns = r.get(8);
            frame.sequence = r.get(8);
            frame.generation = r.get(8);
            const auto key = r.get(1);
            if (key > 1 || r.bytes.empty())
            {
                throw std::runtime_error("Invalid TCP video frame");
            }
            frame.keyframe = key;
            frame.data.assign(r.bytes.begin(), r.bytes.end());
            return frame;
        }
        catch (...)
        {
            failed = true;
            socket.shutdown();
            throw;
        }
    }

    void request_keyframe() override
    {
        if (failed || !w::send(socket, w::Keyframe, {}))
        {
            failed = true;
            socket.shutdown();
            throw std::runtime_error("TCP keyframe request failed");
        }
    }
};

class TcpTransport final : public Transport
{
    std::mutex mutex;
    std::map<std::string, std::weak_ptr<Hub>> hubs;

public:
    std::unique_ptr<Publisher> publisher(const Connection& c, const VideoConfig& v) override
    {
        validate_video_config(v);
        const auto a = address(c);
        if (!a.listen)
        {
            throw std::invalid_argument("TCP publisher requires tcp-listen://");
        }
        std::lock_guard lock(mutex);
        std::erase_if(hubs, [](const auto& entry) { return entry.second.expired(); });
        auto& entry = hubs[c.url];
        auto h = entry.lock();
        if (!h)
        {
            h = std::make_shared<Hub>(a);
            entry = h;
        }
        return std::make_unique<TcpPublisher>(h, v);
    }

    std::unique_ptr<Subscriber> subscriber(const Connection& c, const std::string& peer, const std::string& track) override
    {
        const auto a = address(c);
        if (a.listen)
        {
            throw std::invalid_argument("TCP subscriber requires tcp://");
        }
        return std::make_unique<TcpSubscriber>(a, peer, track);
    }
};
} // namespace

std::unique_ptr<Transport> make_tcp_transport()
{
    return std::make_unique<TcpTransport>();
}
} // namespace core::media_transport
