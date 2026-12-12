// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "messages.hpp"
#include "streams.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
namespace isaaccapture::media_transport
{
/// Provider endpoint and private credential. Never log the token. Factories may block/throw.
struct Connection
{
    std::string url, token;
    bool immediate_playout = false;
    bool gpu_decode = false;
};
/// One fixed-size H.264 track; camera capture, encoding and presentation belong to the application.
/// Future HEVC/AV1 support needs an explicit codec + bitstream format here, with profile/bit-depth
/// constraints and initialization data when required. Default to H.264; reject unsupported combinations.
/// Carry that description to subscribers before frames; layout changes require a plugin ABI revision.
struct VideoConfig
{
    std::string track = "cam";
    std::uint32_t width = 0, height = 0, fps = 30, bitrate_bps = 4000000;
};
// Experimental sender CLOCK_MONOTONIC markers, carried with the matching video frame.
struct FrameTiming
{
    std::array<std::uint64_t, 6> sender_ns{}; // SDK ready, reader ready, encoder begin/end, publish, submit.
    std::uint64_t boot_id = 0;
};
struct EncodedFrame
{
    std::optional<FrameTiming> timing;
    // Owns one Annex-B H.264 access unit. Nonzero timestamp uses the sender's monotonic clock.
    // Applications agree whether it marks capture or frame-ready time; providers do not qualify clocks.
    // For future codecs, keep owned bytes/IDs/timestamps; define the unit per configured format
    // (e.g. HEVC access unit or AV1 temporal unit of OBUs), not an assumed H.264 NAL layout.
    // keyframe must denote a usable random-access point with required initialization available;
    // reordered output also needs explicit presentation/decode timing, beyond this low-delay contract.
    std::vector<std::uint8_t> data;
    std::uint64_t timestamp_us = 0;
    std::uint32_t frame_id = 0;
    bool keyframe = false;
};
/// Apply these requests to the application encoder before publishing its next access unit.
struct Feedback
{
    bool keyframe_requested = false;
    std::optional<std::uint64_t> target_bitrate_bps;
};
struct DecodedFrame
{
    // Keep shared ownership while reading pixels, including after session/Plugin destruction.
    // Missing IDs/timestamps remain absent; remote monotonic time is not local-clock qualified.
    std::optional<FrameTiming> timing;
    // Receiver CLOCK_MONOTONIC nanoseconds; zero means unavailable. FrameTiming uses the sender clock.
    std::uint64_t transport_available_ns = 0, decode_begin_ns = 0, decode_ready_ns = 0;
    std::uint64_t consumer_take_ns = 0;
    // pixels owns either tightly packed host RGBA or synchronized device NV12.
    // NV12 UV begins at pitch * height; retain ownership through GPU consumption.
    enum class Memory
    {
        HostRgba,
        CudaNv12
    };
    Memory memory = Memory::HostRgba;
    std::size_t pitch = 0;
    int device = 0;
    bool full_range = false, bt709 = true;
    std::shared_ptr<const std::uint8_t> pixels;
    std::size_t byte_size = 0;
    int width = 0, height = 0;
    std::optional<std::uint64_t> sender_timestamp_us;
    std::optional<std::uint32_t> frame_id;
};
/// Local worker reads and newest-slot overwrites, not network loss or photon-to-photon latency.
struct ReceiveStats
{
    std::uint64_t received = 0, overwritten = 0;
    std::string decoder;
};
/// Use each session from one application thread. Providers own SDK callbacks and bounded queues.
/// Destructors must stop callbacks and must not throw. No automatic reconnect or replay is promised.
class Publisher
{
public:
    virtual ~Publisher() = default;
    virtual Feedback feedback() = 0;
    // Consumes the owned access unit; false indicates local rejection, not delivery status.
    // Invalid input may throw std::invalid_argument; runtime failures may throw std::exception.
    virtual bool publish(EncodedFrame frame) = 0;
};
class Subscriber
{
public:
    virtual ~Subscriber() = default;
    // Nonblocking newest-frame read; empty means no new frame. Errors throw.
    virtual std::optional<DecodedFrame> take() = 0;
    // Terminal session state; drain take() before ending because a final frame may remain.
    virtual bool finished() = 0;
    virtual ReceiveStats stats() = 0;
};
/// Implement these factories plus Publisher, Subscriber and MessageSession in a new provider.
/// Keep SDK dependencies inside the provider; selecting it must not require other SDKs.
/// Video is Annex-B H.264 in and CPU RGBA out. Adding a codec requires explicit configuration,
/// capability negotiation and matching encoder/decoder support; never infer it from payload bytes.
class Transport
{
public:
    virtual ~Transport() = default;
    virtual std::unique_ptr<MessageSession> messages(const Connection&, const MessageConfig&) = 0;
    virtual std::unique_ptr<Publisher> publisher(const Connection&, const VideoConfig&) = 0;
    virtual std::unique_ptr<Subscriber> subscriber(const Connection&,
                                                   const std::string& publisher,
                                                   const std::string& track) = 0;
};
// Export extern "C" const PluginApi* isaac_media_transport_plugin_v4() returning {4, create, destroy}.
inline constexpr std::uint32_t plugin_abi_version = 4;
inline constexpr const char* plugin_entry_name = "isaac_media_transport_plugin_v4";
// Export extern "C" const PluginApi* isaac_media_transport_plugin_v4() returning {4, create, destroy}.
// Build against matching headers, compiler, standard library and ABI settings. This is an
// experimental same-toolchain C++ ABI, not a stable third-party binary interface.
struct PluginApi
{
    std::uint32_t version;
    Transport* (*create)();
    void (*destroy)(Transport*);
};
using PluginEntry = const PluginApi* (*)();
/// Optional capabilities export: isaac_media_transport_capabilities_v1().
/// Flags describe compiled features, not device availability or a successful connection.
/// Timing support does not qualify remote clocks or promise optical latency measurement.
enum class Capability : std::uint64_t
{
    H264Publish = 1ULL << 0,
    HostRgbaReceive = 1ULL << 1,
    CudaNv12Receive = 1ULL << 2,
    ReliableMessages = 1ULL << 3,
    LossyMessages = 1ULL << 4,
    VideoTimingPublish = 1ULL << 5,
    VideoTimingReceive = 1ULL << 6,
    ImmediatePlayout = 1ULL << 7,
    ContinuousPublish = 1ULL << 8,
    ContinuousReceive = 1ULL << 9
};
constexpr std::uint64_t operator|(Capability a, Capability b)
{
    return static_cast<std::uint64_t>(a) | static_cast<std::uint64_t>(b);
}
constexpr std::uint64_t operator|(std::uint64_t a, Capability b)
{
    return a | static_cast<std::uint64_t>(b);
}
struct ProviderCapabilities
{
    std::uint32_t version = 1;
    std::uint32_t size = sizeof(ProviderCapabilities);
    std::uint64_t flags = 0;
    bool supports(Capability feature) const noexcept
    {
        return (flags & static_cast<std::uint64_t>(feature)) != 0;
    }
};
using CapabilitiesEntry = const ProviderCapabilities* (*)();
/// Loads a trusted absolute library path with RTLD_LOCAL and checks the factory ABI.
/// Sessions and retained pixels keep the provider instance alive. DSOs stay mapped until exit
/// so SDK threads, exit handlers and provider exception destructors retain executable code.
/// Native libraries execute application code: this is not a sandbox or a discovery service.
class Plugin
{
public:
    explicit Plugin(const std::string& library);
    // Missing export means unknown capabilities, preserving existing provider compatibility.
    const std::optional<ProviderCapabilities>& capabilities() const noexcept
    {
        return provider_capabilities;
    }
    std::shared_ptr<MessageSession> messages(const Connection&, const MessageConfig&) const;
    std::shared_ptr<StreamPublisher> stream_publisher(const Connection&, const StreamConfig&) const;
    std::shared_ptr<StreamSubscriber> stream_subscriber(const Connection&, const std::string&, const StreamConfig&) const;
    std::shared_ptr<Publisher> publisher(const Connection&, const VideoConfig&) const;
    std::shared_ptr<Subscriber> subscriber(const Connection&, const std::string& publisher, const std::string& track) const;

private:
    std::optional<ProviderCapabilities> provider_capabilities;
    std::shared_ptr<Transport> transport;
    ContinuousTransport* streams = nullptr;
};
}
