// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <log_bridge/logger.hpp>
#include <media_codec/decoder.hpp>
#include <media_profiling/video_timing.hpp>
#include <media_transport/transport.hpp>
#include <sys/socket.h>
#include <sys/un.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>
namespace mt = isaaccapture::media_transport;
namespace
{
// Owns the helper connection; MBR1 framing is documented beside Go writeAU.
class Socket
{
public:
    int fd = -1;
    ~Socket()
    {
        if (fd >= 0)
            ::close(fd);
    }
    void read(void* data, std::size_t n)
    {
        auto* p = static_cast<std::uint8_t*>(data);
        while (n)
        {
            auto r = ::recv(fd, p, n, 0);
            if (r < 0 && errno == EINTR)
                continue;
            if (r <= 0)
                throw std::runtime_error("RTP adapter disconnected");
            p += r;
            n -= r;
        }
    }
};
// Decodes every access unit before newest-frame delivery; playout is always immediate.
class Subscriber final : public mt::Subscriber
{
    Socket socket;
    std::thread worker;
    std::mutex mutex;
    std::optional<mt::DecodedFrame> latest;
    std::string error;
    bool ended = false;
    mt::ReceiveStats counters;

public:
    Subscriber(const mt::Connection& c, const std::string& publisher, const std::string& track)
    {
        if (!c.url.starts_with("unix:"))
            throw std::invalid_argument("RTP plugin requires --url unix:/absolute/socket");
        const auto path = c.url.substr(5);
        sockaddr_un address{};
        if (path.empty() || path.front() != '/' || path.size() >= sizeof(address.sun_path))
            throw std::invalid_argument("Invalid RTP socket path");
        if (publisher.size() > 256 || track.size() > 256 || publisher.find('\n') != std::string::npos ||
            track.find('\n') != std::string::npos)
            throw std::invalid_argument("Invalid track selection");
        socket.fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (socket.fd < 0)
            throw std::runtime_error("Cannot create RTP socket");
        address.sun_family = AF_UNIX;
        std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
        if (::connect(socket.fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0)
            throw std::runtime_error("Cannot connect to RTP helper: " + std::string(std::strerror(errno)));
        const auto request = publisher + "\n" + track + "\n";
        std::size_t at = 0;
        while (at < request.size())
        {
            auto n = ::send(socket.fd, request.data() + at, request.size() - at, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("RTP selection failed");
            at += n;
        }
        counters.decoder = c.gpu_decode ? "RTP + NVDEC CUDA NV12 (unmodified Go SDK)" : "RTP + FFmpeg CPU H264";
        worker = std::thread(
            [this, gpu = c.gpu_decode]
            {
                try
                {
                    auto decoder = std::make_unique<EncodedDecoder>(gpu);
                    while (true)
                    {
                        std::array<std::uint8_t, 40> h{};
                        socket.read(h.data(), h.size());
                        auto get = [&](std::size_t at, std::size_t n)
                        {
                            std::uint64_t value = 0;
                            for (std::size_t i = 0; i < n; ++i)
                                value |= std::uint64_t(h[at + i]) << (8 * i);
                            return value;
                        };
                        if (std::memcmp(h.data(), "MBR1", 4) || get(36, 4))
                            throw std::runtime_error("Invalid RTP protocol header");
                        const auto size = get(4, 4), flags = get(8, 4), userSize = get(32, 4);
                        if (!size || size > 16 * 1024 * 1024 || userSize > 255 || flags & ~15ULL)
                            throw std::runtime_error("Invalid RTP access-unit bounds");
                        EncodedEvent event;
                        event.encoded_payload.resize(size);
                        event.encoded_keyframe = flags & 1;
                        event.discontinuity = flags & 2;
                        event.native_available_ns = get(24, 8);
                        event.metadata.emplace();
                        if (flags & 4)
                            event.metadata->user_timestamp_us = get(16, 8);
                        if (flags & 8)
                            event.metadata->frame_id = get(12, 4);
                        if (userSize)
                        {
                            event.metadata->user_data.emplace(userSize);
                            socket.read(event.metadata->user_data->data(), userSize);
                        }
                        socket.read(event.encoded_payload.data(), size);
                        auto begin = timing::now();
                        mt::DecodedFrame frame;
                        try
                        {
                            if (!decoder->decode(event, begin, frame))
                            {
                                // Sequence validation also detects losses beyond the RTP helper.
                                if (event.needs_keyframe)
                                {
                                    const char request = 'K';
                                    ::send(socket.fd, &request, 1, MSG_NOSIGNAL | MSG_DONTWAIT);
                                }
                                continue;
                            }
                        }
                        catch (const DecodeError& e)
                        {
                            // LiveKit may send a tiny placeholder at track shutdown. NVDEC rejects
                            // it; reset references and request a real IDR instead of killing the viewer.
                            isaaccapture::Logger::get("isaaccapture.transport.livekit.rtp")
                                ->warn("{}; waiting for IDR", e.what());
                            decoder = std::make_unique<EncodedDecoder>(gpu);
                            const char request = 'K';
                            ::send(socket.fd, &request, 1, MSG_NOSIGNAL | MSG_DONTWAIT);
                            continue;
                        }
                        frame.transport_available_ns = event.native_available_ns;
                        frame.decode_begin_ns = begin;
                        frame.decode_ready_ns = timing::now();
                        if (event.metadata)
                        {
                            frame.frame_id = event.metadata->frame_id;
                            frame.sender_timestamp_us = event.metadata->user_timestamp_us;
                            if (event.metadata->user_data)
                                frame.timing = timing::unpack(*event.metadata->user_data);
                        }
                        std::lock_guard guard(mutex);
                        ++counters.received;
                        if (latest)
                            ++counters.overwritten;
                        latest = std::move(frame);
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard guard(mutex);
                    error = e.what();
                    ended = true;
                }
            });
    }
    ~Subscriber() override
    {
        ::shutdown(socket.fd, SHUT_RDWR);
        if (worker.joinable())
            worker.join();
    }
    std::optional<mt::DecodedFrame> take() override
    {
        std::lock_guard guard(mutex);
        if (!error.empty())
            throw std::runtime_error(error);
        auto frame = std::move(latest);
        latest.reset();
        return frame;
    }
    bool finished() override
    {
        std::lock_guard guard(mutex);
        return ended;
    }
    mt::ReceiveStats stats() override
    {
        std::lock_guard guard(mutex);
        return counters;
    }
};
class Transport final : public mt::Transport
{
public:
    std::unique_ptr<mt::Subscriber> subscriber(const mt::Connection& c, const std::string& p, const std::string& t) override
    {
        return std::make_unique<Subscriber>(c, p, t);
    }
    std::unique_ptr<mt::Publisher> publisher(const mt::Connection&, const mt::VideoConfig&) override
    {
        throw std::runtime_error("RTP adapter is receive-only; publish with the stock LiveKit plugin");
    }
    std::unique_ptr<mt::MessageSession> messages(const mt::Connection&, const mt::MessageConfig&) override
    {
        throw std::runtime_error("RTP adapter does not implement messaging");
    }
};
}
// Frame leases must use the same ABI as the loader and the other providers.
extern "C" const mt::PluginApi* isaac_media_transport_plugin_v5()
{
    static const mt::PluginApi api{ 5, []() -> mt::Transport* { return new Transport; },
                                    [](mt::Transport* p) { delete p; } };
    return &api;
}

extern "C" const mt::ProviderCapabilities* isaac_media_transport_capabilities_v1()
{
    static const mt::ProviderCapabilities capabilities{
        1, sizeof(mt::ProviderCapabilities),
        mt::Capability::HostRgbaReceive | mt::Capability::VideoTimingReceive | mt::Capability::ImmediatePlayout
#ifdef MEDIA_BRIDGE_GPU
            | mt::Capability::CudaNv12Receive
#endif
    };
    return &capabilities;
}
