// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "clock_responder.hpp"
#include "config.hpp"

#include <media_codec/encoder.hpp>
#ifdef MEDIA_BRIDGE_V4L2
#    include "frame_processor.hpp"

#    include <gpu_ops/gpu_step_spec.hpp>
#endif

#include <camera/camera_reader.hpp>
#include <log_bridge/logger.hpp>
#include <media_transport/provider.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace mt = isaaccapture::media_transport;
namespace
{
static_assert(std::atomic<bool>::is_always_lock_free, "Signal stop flag must be lock-free");
std::atomic<bool> stopped{ false };
void stop(int)
{
    stopped.store(true, std::memory_order_relaxed);
}
std::uint64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool keyframe(const std::vector<std::uint8_t>& bytes)
{
    for (std::size_t i = 0; i + 4 < bytes.size(); ++i)
        if (bytes[i] == 0 && bytes[i + 1] == 0 &&
            ((bytes[i + 2] == 1 && (bytes[i + 3] & 31) == 5) ||
             (bytes[i + 2] == 0 && bytes[i + 3] == 1 && (bytes[i + 4] & 31) == 5)))
            return true;
    return false;
}

}
int main(int argc, char** argv)
{
    try
    {
        const auto args = sender_arguments(argc, argv);
        std::string output, url, token_file, plugin_path, ca_file, track_name = "cam";
        std::map<std::string, std::string> track_map;
        bool check_config = false, segment_output = false;
#ifdef MEDIA_BRIDGE_V4L2
        std::string encoder_backend = "v4l2";
#else
        std::string encoder_backend = "software";
#endif
        std::vector<std::string> groups, stream_names, clock_peers;
        EncoderOptions encoder_options;
        std::vector<std::string> gpu_specs;
        bool capture_timestamp = false;
        bool all_streams = false, explicit_track = false;
        double seconds = 15, camera_timeout = 5;
        std::uint32_t bitrate = 4000000;
        bool list = false, latency = true;
        for (int i = 1; i < static_cast<int>(args.size()); ++i)
        {
            const std::string arg = args[i];
            if (arg == "--help")
            {
                std::cout
                    << "media_bridge_sender --config FILE [--check-config] [CLI overrides]\n"
                       "media_bridge_sender --list\n"
                       "media_bridge_sender --group NAME [--group NAME ...] [--stream STREAM_ID ... | --all-streams] [--seconds 15] [--camera-timeout 5] [--bitrate 4000000] [--encoder v4l2|software]\n"
                       "  [--idr-frames N] [--color-range limited|full] [--color-matrix bt601|bt709]\n"
                       "  [--timestamp sdk-ready|capture] [--clock-peer RECORDER_ID ...]\n"
                       "  [--track-map CAMERA_STREAM=PUBLISHED_TRACK ...] [--ca-file FILE] [--segment-output]\n"
                       "  [--gpu-step [STREAM:]NAME=ARGS ...] (V4L2 NV12 only)\n"
                       "  [--transport-plugin /absolute/plugin.so] [--output FILE.h264] [--url tcp-listen://IP:PORT/LOCAL_ID [--token-file FILE] --track cam]\n"
                       "[--profiling on|off|verbose] controls timing metadata (default on; verbose equals on in sender); --latency is a legacy enable alias.\nOne H.264 track per selected stream; multi-stream track names equal camera stream IDs. Bitrate is per track.\n";
                return 0;
            }
            if (arg == "--check-config")
            {
                check_config = true;
                continue;
            }
            if (arg == "--segment-output")
            {
                segment_output = true;
                continue;
            }
            if (arg == "--profiling")
            {
                if (++i == static_cast<int>(args.size()) || (args[i] != "on" && args[i] != "off" && args[i] != "verbose"))
                    throw std::invalid_argument("--profiling must be on, off or verbose");
                latency = args[i] != "off";
                continue;
            }
            if (arg == "--latency")
            {
                latency = true;
                continue;
            }
            if (arg == "--list")
            {
                list = true;
                continue;
            }
            if (arg == "--all-streams")
            {
                all_streams = true;
                continue;
            }
            if (++i == static_cast<int>(args.size()))
                throw std::invalid_argument("Missing value for " + arg);
            const std::string value = args[i];
            if (arg == "--encoder")
                encoder_backend = value;
            else if (arg == "--group")
                groups.push_back(value);
            else if (arg == "--stream")
                stream_names.push_back(value);
            else if (arg == "--output")
                output = value;
            else if (arg == "--url")
                url = value;
            else if (arg == "--transport-plugin")
                plugin_path = value;
            else if (arg == "--token-file")
                token_file = value;
            else if (arg == "--ca-file")
                ca_file = value;
            else if (arg == "--track-map")
            {
                const auto equals = value.find('=');
                if (equals == std::string::npos || equals == 0 || equals + 1 == value.size() ||
                    !track_map.emplace(value.substr(0, equals), value.substr(equals + 1)).second)
                    throw std::invalid_argument("Use distinct --track-map CAMERA_STREAM=PUBLISHED_TRACK entries");
            }
            else if (arg == "--track")
            {
                track_name = value;
                explicit_track = true;
            }
            else if (arg == "--seconds")
            {
                std::size_t used = 0;
                seconds = std::stod(value, &used);
                if (used != value.size() || !std::isfinite(seconds) || seconds < 0 || seconds > 86400)
                    throw std::invalid_argument("seconds must be in [0, 86400]; 0 runs until stopped");
            }
            else if (arg == "--camera-timeout")
            {
                std::size_t used = 0;
                camera_timeout = std::stod(value, &used);
                if (used != value.size() || !std::isfinite(camera_timeout) || camera_timeout <= 0 || camera_timeout > 15)
                    throw std::invalid_argument("camera-timeout must be in (0, 15] seconds");
            }
            else if (arg == "--gpu-step")
                gpu_specs.push_back(value);
            else if (arg == "--clock-peer")
                clock_peers.push_back(value);
            else if (arg == "--timestamp")
            {
                if (value != "sdk-ready" && value != "capture")
                    throw std::invalid_argument("timestamp must be sdk-ready or capture");
                capture_timestamp = value == "capture";
            }
            else if (arg == "--color-range")
            {
                if (value != "limited" && value != "full")
                    throw std::invalid_argument("color-range must be limited or full");
                encoder_options.full_range = value == "full";
            }
            else if (arg == "--color-matrix")
            {
                if (value != "bt601" && value != "bt709")
                    throw std::invalid_argument("color-matrix must be bt601 or bt709");
                encoder_options.bt709 = value == "bt709";
            }
            else if (arg == "--idr-frames")
            {
                std::size_t used = 0;
                const auto parsed = std::stoull(value, &used);
                if (used != value.size() || parsed < 1 || parsed > 36000)
                    throw std::invalid_argument("idr-frames must be 1..36000");
                encoder_options.idr_frames = static_cast<std::uint32_t>(parsed);
            }
            else if (arg == "--bitrate")
            {
                std::size_t used = 0;
                const auto parsed = std::stoull(value, &used);
                if (used != value.size() || parsed < 100000 || parsed > 100000000)
                    throw std::invalid_argument("bitrate must be 100000..100000000 bits/s");
                bitrate = static_cast<std::uint32_t>(parsed);
            }
            else
                throw std::invalid_argument("Unknown option: " + arg);
        }
        if (list)
        {
            for (const auto& listing : core::camera::CameraReader::list())
            {
                std::cout << listing.group.id << " endpoint=" << listing.endpoint << " " << listing.unsupported << '\n';
                for (const auto& stream : listing.group.streams)
                    std::cout << "  " << stream.id << " " << stream.width << "x" << stream.height << " "
                              << stream.frame_rate << " fps\n";
            }
            return 0;
        }
        if (groups.empty() || (output.empty() && url.empty()))
            throw std::invalid_argument("Supply --group and --output and/or --url");
        if (!token_file.empty() && url.empty())
            throw std::invalid_argument("--token-file requires --url");
        if (!url.empty() && !plugin_path.empty() && token_file.empty())
            throw std::invalid_argument("The selected transport plugin requires --token-file");
        if (!clock_peers.empty() && url.empty())
            throw std::invalid_argument("--clock-peer requires a transport connection");
        if (clock_peers.size() > 8 ||
            std::set<std::string>(clock_peers.begin(), clock_peers.end()).size() != clock_peers.size())
            throw std::invalid_argument("Choose at most eight distinct clock peers");
        if (all_streams && !stream_names.empty())
            throw std::invalid_argument("Choose --all-streams or explicit --stream selections");
        if (std::set<std::string>(groups.begin(), groups.end()).size() != groups.size() ||
            std::set<std::string>(stream_names.begin(), stream_names.end()).size() != stream_names.size())
            throw std::invalid_argument("Duplicate group or stream selection");
        if (!track_map.empty() && explicit_track)
            throw std::invalid_argument("Use --track or --track-map, not both");
        std::set<std::string> names;
        for (const auto& [source, name] : track_map)
            if (!names.insert(name).second)
                throw std::invalid_argument("Published track names must be unique");
        if (encoder_backend != "v4l2" && encoder_backend != "software")
            throw std::invalid_argument("encoder must be v4l2 or software");
#ifndef MEDIA_BRIDGE_V4L2
        if (encoder_backend == "v4l2" || !gpu_specs.empty())
            throw std::invalid_argument("This sender was built without V4L2/GPU processing");
#endif
#ifndef MEDIA_BRIDGE_SOFTWARE_ENCODER
        if (encoder_backend == "software")
            throw std::invalid_argument("This sender was built without the software encoder");
#endif
#ifdef MEDIA_BRIDGE_V4L2
        std::vector<camera_bridge::GpuStepOption> gpu_options;
        for (const auto& spec : gpu_specs)
        {
            auto parsed = camera_bridge::parse_gpu_step_option(spec);
            if (!parsed)
                throw std::invalid_argument("Invalid --gpu-step: " + spec);
            gpu_options.push_back(*parsed);
        }
        if (!gpu_options.empty() && encoder_backend != "v4l2")
            throw std::invalid_argument("GPU steps require the V4L2 encoder");
#endif
        if (check_config)
        {
            std::cout << "Sender configuration parsed successfully; camera and network readiness are not checked.\n";
            return 0;
        }
        if (!ca_file.empty() && setenv("SSL_CERT_FILE", ca_file.c_str(), 1) != 0)
            throw std::runtime_error("Cannot configure TLS CA file");
        struct Track
        {
            std::uint32_t index, fps;
            std::string name;
            std::unique_ptr<Encoder> encoder;
            std::shared_ptr<mt::Publisher> source;
            std::uint64_t bytes = 0, previous_bytes = 0, rejected_since = 0;
            std::uint32_t target_bitrate = 0;
#ifdef MEDIA_BRIDGE_V4L2
            std::unique_ptr<FrameProcessor> processor;
#endif
        };
        struct Group
        {
            explicit Group(const std::string& id) : reader(core::camera::CameraReader::open(id))
            {
            }
            core::camera::CameraReader reader;
            std::vector<Track> tracks;
            std::uint64_t count = 0, skipped = 0, previous_count = 0, last_frame = now_ns();
            std::uint32_t generation = 0;
            std::uint64_t sequence = 0, completed = 0, empty_reads = 0, last_wait_report = 0, last_timestamp_us = 0;
        };
        std::vector<std::unique_ptr<Group>> inputs;
        std::set<std::string> found;
        std::size_t track_count = 0;
        for (const auto& group : groups)
        {
            auto input = std::make_unique<Group>(group);
            const auto& streams = input->reader.group().streams;
            if (!all_streams && stream_names.empty() && (groups.size() != 1 || streams.size() != 1))
                throw std::runtime_error("Select streams with --stream or --all-streams (see --list)");
            for (std::size_t index = 0; index < streams.size(); ++index)
            {
                const auto& stream = streams[index];
                if (!all_streams && !stream_names.empty() &&
                    std::find(stream_names.begin(), stream_names.end(), stream.id) == stream_names.end())
                    continue;
                if (!found.insert(stream.id).second)
                    throw std::runtime_error("Stream IDs must be unique across selected groups");
                if (!std::isfinite(stream.frame_rate) || stream.frame_rate < 1 || stream.frame_rate > 120 ||
                    std::abs(std::round(stream.frame_rate) - stream.frame_rate) > .01)
                    throw std::runtime_error("Sender requires integer camera fps in 1..120");
                const auto fps = static_cast<std::uint32_t>(std::round(stream.frame_rate));
                input->tracks.push_back({ static_cast<std::uint32_t>(index), fps, stream.id, {}, {} });
                ++track_count;
            }
            if (input->tracks.empty())
                throw std::runtime_error("No selected streams in group " + group);
            inputs.push_back(std::move(input));
        }
        for (const auto& name : stream_names)
            if (!found.count(name))
                throw std::runtime_error("Unknown stream: " + name);
        for (const auto& [source, name] : track_map)
            if (!found.count(source))
                throw std::invalid_argument("Unknown track-map camera stream: " + source);
        if (!track_count || track_count > 8)
            throw std::runtime_error("Select between one and eight streams");
        if (track_count > 1 && (!output.empty() || explicit_track))
            throw std::runtime_error("--output and --track are single-stream options; multi-stream tracks use stream IDs");
#ifdef MEDIA_BRIDGE_V4L2
        if (auto bad = camera_bridge::gpu_step_for_unknown_stream(gpu_options, { found.begin(), found.end() }))
            throw std::invalid_argument("Unknown processing stream: " + bad->stream);
        if (camera_bridge::gpu_step_shared_between_cameras(gpu_options, track_count))
            throw std::invalid_argument("Stereo rectification needs an explicit stream for each table");
#else
        if (!gpu_specs.empty())
            throw std::invalid_argument("GPU steps require a V4L2 sender build");
#endif
        mt::Connection connection;
        std::unique_ptr<mt::Provider> plugin;
        if (!url.empty())
        {
            connection.url = url;
            if (!token_file.empty())
            {
                std::ifstream token_input(token_file);
                if (!token_input)
                    throw std::runtime_error("Cannot open token file");
                connection = { url, std::string((std::istreambuf_iterator<char>(token_input)), {}) };
                while (!connection.token.empty() && (connection.token.back() == '\n' || connection.token.back() == '\r'))
                    connection.token.pop_back();
                if (connection.token.empty())
                    throw std::runtime_error("Empty token file");
            }
            plugin = std::make_unique<mt::Provider>(plugin_path);
        }
        for (auto& input : inputs)
            for (auto& track : input->tracks)
            {
                track.target_bitrate = bitrate;
                const auto& stream = input->reader.group().streams[track.index];
                const core::camera::StreamDescription* encoded = &stream;
#ifdef MEDIA_BRIDGE_V4L2
                const auto steps = camera_bridge::gpu_steps_for_stream(gpu_options, stream.id);
                if (!steps.empty())
                {
                    track.processor = std::make_unique<FrameProcessor>(stream, steps, encoder_options.full_range);
                    encoded = &track.processor->description();
                }
#endif
                if (const auto alias = track_map.find(stream.id); alias != track_map.end())
                    track.name = alias->second;
                else if (track_count == 1)
                    track.name = track_name;
                auto track_options = encoder_options;
#ifdef MEDIA_BRIDGE_V4L2
                track_options.processed_dmabuf = bool(track.processor);
#endif
                track.encoder = make_encoder(encoder_backend, encoded->width, encoded->height, track.fps, bitrate,
                                             encoded->memory == core::camera::MemoryKind::DMABUF &&
                                                 encoded->pixel_format == core::camera::PixelFormat::NV12,
                                             track_options);
            }
        names.clear();
        for (const auto& input : inputs)
            for (const auto& track : input->tracks)
                if (!names.insert(track.name).second)
                    throw std::invalid_argument("Published track names collide with an unmapped stream");
        // Validate and prepare every camera's processing before joining the room.
        for (auto& input : inputs)
            for (auto& track : input->tracks)
            {
                const core::camera::StreamDescription* encoded = &input->reader.group().streams[track.index];
#ifdef MEDIA_BRIDGE_V4L2
                if (track.processor)
                    encoded = &track.processor->description();
#endif
                if (plugin)
                    track.source = plugin->publisher(
                        connection, { track.name, encoded->width, encoded->height, track.fps, bitrate });
            }
        std::unique_ptr<ClockResponder> clock;
        if (!clock_peers.empty())
            clock = std::make_unique<ClockResponder>(*plugin, connection, clock_peers);
        const auto close_file = [](std::FILE* stream) { std::fclose(stream); };
        std::unique_ptr<std::FILE, decltype(close_file)> file(nullptr, close_file);
        if (!output.empty())
        {
            // Supervised retries keep each partial recording in its own exclusively created file.
            int fd;
            if (segment_output)
            {
                output += ".XXXXXX";
                fd = ::mkostemp(output.data(), O_CLOEXEC);
            }
            else
                fd = ::open(output.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd < 0)
                throw std::runtime_error("Cannot create encoded output; choose a new writable path");
            file.reset(::fdopen(fd, "wb"));
            if (!file)
            {
                ::close(fd);
                throw std::runtime_error("Cannot open encoded output stream");
            }
        }
        std::uint64_t boot_id = 14695981039346656037ULL;
        if (latency)
        {
            std::ifstream boot("/proc/sys/kernel/random/boot_id");
            std::string id;
            std::getline(boot, id);
            if (id.empty())
            {
                latency = false;
                isaaccapture::Logger::get("isaaccapture.media_bridge.sender")
                    ->warn("Cannot identify client clock boot; continuing capture without profiling markers");
            }
            for (unsigned char c : id)
            {
                boot_id ^= c;
                boot_id *= 1099511628211ULL;
            }
        }
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        const auto logger = isaaccapture::Logger::get("isaaccapture.media_bridge.sender");
        if (file)
            logger->info("Encoded recording: {}", output);
        auto timed = [&](const char* stage, const std::string& id, auto&& operation)
        {
            const auto begin = now_ns();
            operation();
            const auto elapsed = now_ns() - begin;
            logger->debug("Sender stage={} id={} elapsed_ms={:.2f}", stage, id, elapsed / 1e6);
            if (elapsed > 250000000ULL)
                logger->warn("Slow sender stage={} id={} elapsed_ms={:.2f}", stage, id, elapsed / 1e6);
        };
        logger->info(
            "Recorder timestamp={} on sender CLOCK_MONOTONIC; colour={}/{}; IDR={} (0=one second); clock peers={}",
            capture_timestamp ? "sensor-capture" : "sdk-ready", encoder_options.full_range ? "full" : "limited",
            encoder_options.bt709 ? "bt709" : "bt601", encoder_options.idr_frames, clock_peers.size());
        const auto start = now_ns();
        auto report = start;
        double previous_report_ms = 0;
        for (auto& input : inputs)
            input->last_frame = start;
        logger->info("Sending {} video tracks; target={} bps per track, aggregate={} bps", track_count, bitrate,
                     std::uint64_t(bitrate) * track_count);
        while (!stopped && (seconds == 0 || (now_ns() - start) / 1e9 < seconds))
        {
            if (clock)
                clock->check();
            for (auto& input : inputs)
            {
                const auto read_begin = now_ns();
                auto frames = input->reader.next(std::chrono::milliseconds(1));
                const auto read_end = now_ns();
                if (read_end - read_begin > 250000000ULL)
                    logger->warn("Slow CameraReader group={} read_ms={:.2f} returned_frame={}",
                                 input->reader.group().id, (read_end - read_begin) / 1e6, bool(frames));
                if (!frames)
                {
                    ++input->empty_reads;
                    const auto gap = read_end - input->last_frame;
                    if (gap > 1000000000ULL && read_end - input->last_wait_report > 1000000000ULL)
                    {
                        logger->warn(
                            "Camera wait group={} sequence={} gap_ms={:.2f} since_publish_ms={:.2f} empty_reads={} last_read_ms={:.2f}",
                            input->reader.group().id, input->sequence, gap / 1e6,
                            input->completed ? (read_end - input->completed) / 1e6 : -1.0, input->empty_reads,
                            (read_end - read_begin) / 1e6);
                        input->last_wait_report = read_end;
                    }
                    if (gap / 1e9 > camera_timeout)
                        throw std::runtime_error("Camera delivery timed out after " + std::to_string(camera_timeout) +
                                                 " seconds: " + input->reader.group().id);
                    // A sub-millisecond remaining reader deadline can round to a nonblocking poll.
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                if (input->empty_reads && read_end - input->last_frame > 1000000000ULL)
                    logger->info("Camera delivery resumed group={} gap_ms={:.2f} empty_reads={}",
                                 input->reader.group().id, (read_end - input->last_frame) / 1e6, input->empty_reads);
                input->empty_reads = 0;
                input->last_frame = read_end;
                input->sequence = frames->sequence();
                input->skipped += frames->skipped();
                const bool force = input->count == 0 || input->generation != frames->generation();
                input->generation = frames->generation();
                const auto timeline = frames->timeline();
                if (timeline.sdk_ready_ns <= 0 || static_cast<std::uint64_t>(timeline.sdk_ready_ns) > input->last_frame)
                {
                    logger->warn("Dropping frame with invalid camera SDK-ready CLOCK_MONOTONIC timestamp");
                    continue;
                }
                const auto timestamp = capture_timestamp ? timeline.capture_ns : timeline.sdk_ready_ns;
                if (timestamp <= 0 || timestamp > timeline.sdk_ready_ns)
                    throw std::runtime_error(
                        "Camera capture timestamp unavailable or outside the host monotonic timeline; use --timestamp sdk-ready for frame-ready recording");
                const auto stamp = static_cast<std::uint64_t>(timestamp / 1000);
                if (stamp <= input->last_timestamp_us)
                    throw std::runtime_error(
                        "Camera timestamp did not advance; restart sender after checking camera clock");
                input->last_timestamp_us = stamp;
                const auto frame_id = static_cast<std::uint32_t>(frames->sequence());
                // Keep both eyes leased until the encoders finish reading their DMA-BUFs.
                for (auto& track : input->tracks)
                {
                    auto image = frames->image(track.index);
#ifdef MEDIA_BRIDGE_V4L2
                    if (track.processor)
                        timed("process", track.name, [&] { image = track.processor->process(image); });
#endif
                    timed("prepare_input", track.name, [&] { track.encoder->prepare_input(image); });
                }
                for (auto& track : input->tracks)
                {
                    bool key = force || track.rejected_since ||
                               input->count % (encoder_options.idr_frames ? encoder_options.idr_frames : track.fps) == 0;
                    if (track.source)
                    {
                        const auto feedback = track.source->feedback();
                        key = key || feedback.keyframe_requested;
                        if (feedback.target_bitrate_bps && *feedback.target_bitrate_bps > 0)
                        {
                            track.target_bitrate = static_cast<std::uint32_t>(
                                std::clamp<std::uint64_t>(*feedback.target_bitrate_bps, 100000, bitrate));
                            timed("set_bitrate", track.name, [&] { track.encoder->set_bitrate(track.target_bitrate); });
                        }
                    }
                    std::vector<std::uint8_t> payload;
                    const auto encoder_begin = now_ns();
                    timed("encode", track.name, [&] { payload = track.encoder->encode(stamp, key); });
                    const auto encoder_end = now_ns();
                    if (keyframe(payload))
                        logger->debug(
                            "Encoded keyframe: track={} frame_id={} bytes={}", track.name, frame_id, payload.size());
                    if (file && std::fwrite(payload.data(), 1, payload.size(), file.get()) != payload.size())
                        throw std::runtime_error("Encoded output write failed");
                    track.bytes += payload.size();
                    if (track.source)
                    {
                        mt::EncodedFrame frame;
                        frame.keyframe = keyframe(payload);
                        frame.timestamp_us = stamp;
                        frame.frame_id = frame_id;
                        frame.data = std::move(payload);
                        if (latency)
                            frame.timing = mt::FrameTiming{ { static_cast<std::uint64_t>(timeline.sdk_ready_ns),
                                                              read_end, encoder_begin, encoder_end, now_ns(), 0 },
                                                            boot_id };
                        bool accepted = false;
                        timed("publish", track.name, [&] { accepted = track.source->publish(std::move(frame)); });
                        if (accepted)
                            track.rejected_since = 0;
                        else
                        {
                            if (!track.rejected_since)
                                track.rejected_since = now_ns();
                            if (now_ns() - track.rejected_since > 5000000000ULL)
                                throw std::runtime_error("Transport rejected encoded frames for five seconds: " +
                                                         track.name);
                        }
                    }
                }
                timed("release", input->reader.group().id, [&] { frames->release(); });
                input->completed = now_ns();
                ++input->count;
            }
            const auto now = now_ns();
            if (now - report >= 5000000000ULL)
            {
                double aggregate = 0;
                for (auto& input : inputs)
                {
                    for (auto& track : input->tracks)
                    {
                        const double mbps = (track.bytes - track.previous_bytes) * 8000.0 / (now - report);
                        aggregate += mbps;
                        logger->info(
                            "track={} frames={} skipped={} interval_fps={:.1f} payload_mbps={:.2f} target_bps={}",
                            track.name, input->count, input->skipped,
                            (input->count - input->previous_count) * 1e9 / (now - report), mbps, track.target_bitrate);
                        track.previous_bytes = track.bytes;
                    }
                    input->previous_count = input->count;
                }
                logger->info(
                    "Aggregate encoded payload: {:.2f} Mbps across {} tracks (excludes network overhead); previous_report_ms={:.2f}",
                    aggregate, track_count, previous_report_ms);
                previous_report_ms = (now_ns() - now) / 1e6;
                report = now;
            }
        }
        for (auto& input : inputs)
        {
            if (!input->count)
                throw std::runtime_error("No frames encoded: " + input->reader.group().id);
            for (auto& track : input->tracks)
            {
                logger->info("Finished: track={} frames={} skipped={} payload_bytes={}", track.name, input->count,
                             input->skipped, track.bytes);
                track.source.reset();
            }
        }
        plugin.reset();
        if (file)
        {
            if (std::fclose(file.release()) != 0)
                throw std::runtime_error("Encoded output close failed");
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Media bridge: " << error.what() << '\n';
        return 1;
    }
}
