// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "helper_process.hpp"
#include "rtp.hpp"

#include <media_transport/transport.hpp>
#include <sys/socket.h>
#include <sys/un.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <limits>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>

namespace core::media_transport
{
namespace
{
class Socket
{
public:
    int fd = -1;

    ~Socket()
    {
        if (fd >= 0)
        {
            ::close(fd);
        }
    }

    bool ready(std::chrono::milliseconds timeout)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        for (;;)
        {
            pollfd poll_fd{ fd, POLLIN, 0 };
            const auto remaining =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
            const int result = ::poll(&poll_fd, 1, static_cast<int>(std::clamp<std::int64_t>(remaining, 0, 30000)));
            if (result < 0 && errno == EINTR)
            {
                continue;
            }
            if (result < 0)
            {
                throw std::runtime_error("RTP helper poll failed");
            }
            return result != 0;
        }
    }

    void read(void* output, std::size_t size, std::chrono::steady_clock::time_point deadline)
    {
        auto* bytes = static_cast<std::uint8_t*>(output);
        while (size)
        {
            const auto remaining =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            if (remaining.count() <= 0 || !ready(remaining))
            {
                throw std::runtime_error("RTP helper record timed out");
            }
            const auto count = ::recv(fd, bytes, size, MSG_DONTWAIT);
            if (count < 0 && (errno == EINTR || errno == EAGAIN))
            {
                continue;
            }
            if (count <= 0)
            {
                throw std::runtime_error("RTP helper disconnected");
            }
            bytes += count;
            size -= count;
        }
    }
};

std::uint64_t read_le(const std::uint8_t* bytes, unsigned size)
{
    std::uint64_t value = 0;
    for (unsigned i = 0; i < size; ++i)
    {
        value |= std::uint64_t(bytes[i]) << (i * 8);
    }
    return value;
}

class RtpSubscriber final : public Subscriber
{
public:
    RtpSubscriber(const Connection& connection, const std::string& publisher, const std::string& track)
    {
        std::string path;
        if (connection.url.starts_with("unix:/"))
            path = connection.url.substr(5);
        else
        {
            helper_ = acquire_rtp_helper(connection);
            path = helper_->socket_path();
        }
        sockaddr_un address{};
        if (path.size() >= sizeof(address.sun_path) || publisher.empty() || publisher.size() > 256 || track.empty() ||
            track.size() > 256 || publisher.find_first_of("\r\n") != std::string::npos ||
            track.find_first_of("\r\n") != std::string::npos)
        {
            throw std::invalid_argument("Invalid RTP subscription");
        }
        socket_.fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (socket_.fd < 0)
        {
            throw std::runtime_error("Cannot create RTP socket");
        }
        address.sun_family = AF_UNIX;
        std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
        if (::connect(socket_.fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0)
        {
            throw std::runtime_error("Cannot connect to RTP helper");
        }
        const auto request = publisher + "\n" + track + "\n";
        std::size_t sent = 0;
        while (sent < request.size())
        {
            const auto count =
                ::send(socket_.fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (count < 0 && errno == EINTR)
            {
                continue;
            }
            if (count <= 0)
            {
                throw std::runtime_error("RTP subscription failed");
            }
            sent += count;
        }
        config_.track = track;
        pending_.emplace();
        if (!read_frame(*pending_, std::chrono::seconds(3)))
        {
            throw std::runtime_error("No video from RTP helper");
        }
    }

    const VideoConfig& config() const override
    {
        return config_;
    }

    bool next(EncodedFrame& frame, std::chrono::milliseconds timeout) override
    {
        if (pending_)
        {
            frame = std::move(*pending_);
            pending_.reset();
            return true;
        }
        return read_frame(frame, timeout);
    }

    void request_keyframe() override
    {
        const char key = 'K';
        const auto count = ::send(socket_.fd, &key, 1, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (count < 0 && errno != EINTR && errno != EAGAIN)
        {
            throw std::runtime_error("RTP keyframe request failed");
        }
    }

private:
    bool read_frame(EncodedFrame& frame, std::chrono::milliseconds timeout)
    {
        if (!socket_.ready(timeout))
        {
            return {};
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        std::array<std::uint8_t, 40> header{};
        socket_.read(header.data(), header.size(), deadline);
        const auto size = read_le(header.data() + 4, 4);
        const auto flags = read_le(header.data() + 8, 4);
        const auto user_size = read_le(header.data() + 32, 4);
        if (std::memcmp(header.data(), "MBR1", 4) || read_le(header.data() + 36, 4) || !size ||
            size > 16 * 1024 * 1024 || flags & ~15ULL || user_size != 36)
        {
            throw std::runtime_error("Invalid RTP access unit or missing video descriptor");
        }
        std::array<std::uint8_t, 36> descriptor{};
        socket_.read(descriptor.data(), descriptor.size(), deadline);
        if (std::memcmp(descriptor.data(), "MVC2", 4))
        {
            throw std::runtime_error("Unknown RTP video descriptor");
        }
        VideoConfig config = config_;
        config.width = read_le(descriptor.data() + 4, 4);
        config.height = read_le(descriptor.data() + 8, 4);
        config.fps = read_le(descriptor.data() + 12, 4);
        config.bitrate_bps = read_le(descriptor.data() + 16, 4);
        validate_video_config(config);
        if (config_.width &&
            (config.width != config_.width || config.height != config_.height || config.fps != config_.fps))
        {
            throw std::runtime_error("RTP video format changed");
        }
        config_ = config;
        frame.keyframe = flags & 1;
        frame.sequence = read_le(descriptor.data() + 20, 8);
        frame.generation = read_le(descriptor.data() + 28, 8);
        // A replacement publisher can restart its ordinal while the helper socket survives.
        if (last_sequence_ && (frame.sequence <= *last_sequence_ || frame.generation != generation_))
        {
            throw std::runtime_error("LiveKit publication restarted; reconnect the camera group");
        }
        last_sequence_ = frame.sequence;
        generation_ = frame.generation;
        const auto capture_us = read_le(header.data() + 16, 8);
        if (capture_us > std::numeric_limits<std::uint64_t>::max() / 1000)
        {
            throw std::runtime_error("Invalid RTP capture timestamp");
        }
        frame.capture_ns = flags & 4 ? capture_us * 1000 : 0;
        frame.data.resize(size);
        socket_.read(frame.data.data(), frame.data.size(), deadline);
        return true;
    }

    std::shared_ptr<RtpHelper> helper_;
    Socket socket_;
    VideoConfig config_;
    std::optional<EncodedFrame> pending_;
    std::optional<std::uint64_t> last_sequence_;
    std::uint64_t generation_ = 0;
};
}

std::unique_ptr<Subscriber> make_rtp_subscriber(const Connection& connection,
                                                const std::string& publisher,
                                                const std::string& track)
{
    return std::make_unique<RtpSubscriber>(connection, publisher, track);
}
}
