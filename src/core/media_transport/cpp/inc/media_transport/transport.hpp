// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace core::media_transport
{
/// One displayed frame per access unit, 8-bit 4:2:0, no frame reordering.
/// H.264/HEVC use Annex B; AV1 uses size-delimited OBUs, not IVF.
enum class VideoCodec : std::uint8_t
{
    H264 = 1,
    HEVC = 2,
    AV1 = 3
};

struct Connection
{
    std::string url; ///< Backend endpoint; TCP includes /local-participant identity.
    std::string token; ///< Private credential; empty for TCP. Never log it.
};

struct VideoConfig
{
    std::string track; ///< Nonempty track identity, unique within the publisher.
    std::uint32_t width = 0; ///< Positive even width in pixels.
    std::uint32_t height = 0; ///< Positive even height in pixels.
    std::uint32_t fps = 30; ///< Nominal frames per second.
    std::uint32_t bitrate_bps = 4000000; ///< Initial encoded bitrate target.
    VideoCodec codec = VideoCodec::H264;
};

struct EncodedFrame
{
    std::vector<std::uint8_t> data; ///< Owned complete access unit; nonempty when submitted.
    std::uint64_t capture_ns = 0; ///< Source CLOCK_MONOTONIC; zero means
                                  ///< unavailable, not host-qualified.
    std::uint64_t sequence = 0; ///< Strictly increasing source ordinal per
                                ///< publication; gaps signal lost references.
    bool keyframe = false; ///< Independently decodable, including sequence/parameter headers.
    // LiveKit publications reconnect independently: paired tracks can temporarily
    // belong to different camera opens even while their subscriber sockets survive.
    // Share this epoch across paired tracks and change it when reopening the source.
    std::uint64_t generation = 0;
};

struct Feedback
{
    bool keyframe_requested = false; ///< Generate a random-access frame on the next submission.
    std::optional<std::uint64_t> target_bitrate_bps; ///< Absent means retain the current target.
    /// False lets the sender skip encoding. Backends unable to detect subscribers must return true,
    /// which means the sender may spend encoder work even when nobody is listening.
    bool ready = true;
};

/// Single application thread per session. Factories and I/O may throw on
/// failure. Destruction stops workers; providers retain no references to
/// caller-owned buffers.
class Publisher
{
public:
    virtual ~Publisher() = default;
    virtual Feedback feedback() = 0;
    /// Bounded local admission, not delivery acknowledgement. False requests
    /// dropping until a keyframe.
    /// May consume the payload and return reusable storage in frame.data;
    /// that storage is no longer referenced by backend I/O.
    virtual bool publish(EncodedFrame&& frame) = 0;
};

class Subscriber
{
public:
    virtual ~Subscriber() = default;
    virtual const VideoConfig& config() const = 0;
    /// Read the next access unit into reusable caller storage. Return false on
    /// timeout while a camera is idle. Backends must detect loss of contact
    /// with the publisher and throw so the caller can resubscribe.
    virtual bool next(EncodedFrame& frame, std::chrono::milliseconds timeout) = 0;
    virtual void request_keyframe() = 0;
};

class Transport
{
public:
    virtual ~Transport() = default;
    /// Factories may be called concurrently by independent camera workers.
    virtual std::unique_ptr<Publisher> publisher(const Connection&, const VideoConfig&) = 0;
    virtual std::unique_ptr<Subscriber> subscriber(const Connection&,
                                                   const std::string& publisher,
                                                   const std::string& track) = 0;
};

void validate_video_config(const VideoConfig&);
/// Returns a backend compiled into this build. Unknown/disabled names throw
/// before any connection.
std::unique_ptr<Transport> make_transport(const std::string& backend);
} // namespace core::media_transport
