// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tcp/tcp_socket.hpp>

#include <array>
#include <chrono>
#include <optional>
#include <span>
#include <vector>

namespace core::media_transport::tcp_wire
{

using Bytes = std::vector<std::uint8_t>;
using namespace std::chrono_literals;
constexpr std::uint16_t protocol_version = 4;
constexpr std::size_t max_frame = 16 * 1024 * 1024;

enum Type : std::uint32_t
{
    Hello = 1,
    Video = 2,
    Ack = 4,
    Keyframe = 6,
    EndVideo = 255
};

inline void put(Bytes& b, std::uint64_t n, unsigned width = 4)
{
    for (unsigned i = width; i > 0; --i)
    {
        b.push_back(static_cast<std::uint8_t>(n >> ((i - 1) * 8)));
    }
}

inline void text(Bytes& b, const std::string& s)
{
    put(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Reader
{
    std::span<const std::uint8_t> bytes;

    std::uint64_t get(unsigned n = 4)
    {
        if (bytes.size() < n)
        {
            throw std::runtime_error("Truncated TCP media record");
        }
        std::uint64_t v = 0;
        for (unsigned i = 0; i < n; ++i)
        {
            v = (v << 8) | bytes[i];
        }
        bytes = bytes.subspan(n);
        return v;
    }

    std::string text(std::size_t limit)
    {
        const auto n = get();
        if (!n || n > limit || n > bytes.size())
        {
            throw std::runtime_error("Invalid TCP identifier length");
        }
        std::string s(bytes.begin(), bytes.begin() + n);
        bytes = bytes.subspan(n);
        if (s.find('\0') != std::string::npos)
        {
            throw std::runtime_error("NUL in TCP identifier");
        }
        return s;
    }

    void end() const
    {
        if (!bytes.empty())
        {
            throw std::runtime_error("Trailing TCP record bytes");
        }
    }
};

inline bool send(core::TcpSocket& s, Type type, const Bytes& data)
{
    Bytes header{ 'M', 'B', 'T', 'C' };
    put(header, protocol_version, 2);
    put(header, type, 2);
    put(header, data.size());
    return s.send_all(header.data(), header.size()) && s.send_all(data.data(), data.size());
}

// Check type and length before allocating. One record body must complete within
// the socket's stall bound; idle readers poll so destruction can interrupt them.
inline std::optional<Bytes> receive(core::TcpSocket& s,
                                    Type expected,
                                    std::size_t limit,
                                    std::chrono::milliseconds idle = 100ms,
                                    bool* ended = nullptr,
                                    std::optional<std::chrono::steady_clock::time_point> deadline = {})
{
    std::array<std::uint8_t, 12> h{};
    const auto status = deadline ? s.recv_until(h.data(), h.size(), *deadline) : s.recv_all(h.data(), h.size(), idle);
    if (status == core::RecvResult::Timeout)
    {
        return {};
    }

    if (status != core::RecvResult::Ok)
    {
        throw std::runtime_error("TCP peer disconnected or stalled");
    }

    Reader r{ h };
    if (r.get() != 0x4d425443)
    {
        throw std::runtime_error("Invalid TCP media magic");
    }

    if (r.get(2) != protocol_version)
    {
        throw std::runtime_error("Unsupported TCP media version; rebuild both endpoints");
    }

    const auto type = r.get(2);
    const auto n = r.get();
    if (ended && expected == Video && type == EndVideo && n == 0)
    {
        *ended = true;
        return {};
    }

    if (type != expected)
    {
        throw std::runtime_error("Unexpected TCP media record type");
    }

    if (n > limit)
    {
        throw std::runtime_error("TCP media record exceeds limit");
    }

    Bytes data(n);
    if (s.recv_until(data.data(), data.size(),
                     deadline.value_or(std::chrono::steady_clock::now() + core::kMidReadStall)) != core::RecvResult::Ok)
    {
        throw std::runtime_error("Incomplete TCP media record");
    }

    return data;
}

}
