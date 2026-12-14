// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifdef MEDIA_BRIDGE_HOST_PROCESSING
#    include "gpu_processor.hpp"
#endif
#include "latency.hpp"
#ifdef MEDIA_BRIDGE_GPU
#    include "gpu_display.hpp"
#endif
#include "stereo_pair.hpp"
#ifdef MEDIA_BRIDGE_XR
#    include "xr_display.hpp"
#endif

#ifdef MEDIA_BRIDGE_HOST_PROCESSING
#    include <gpu_ops/gpu_step_spec.hpp>
#endif
#include <log_bridge/logger.hpp>
#include <media_transport/provider.hpp>

#include <SDL.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <deque>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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
using Clock = std::chrono::steady_clock;
class Display
{
public:
    Display(bool enabled, const std::vector<std::string>& names)
        : enabled(enabled), textures(names.size(), nullptr), widths(names.size()), heights(names.size())
    {
        for (const auto& name : names)
        {
            if (!title.empty())
                title += " | ";
            title += name;
        }
        if (enabled && SDL_Init(SDL_INIT_VIDEO) != 0)
            throw std::runtime_error(SDL_GetError());
    }
    ~Display()
    {
        for (auto* texture : textures)
            if (texture)
                SDL_DestroyTexture(texture);
        if (renderer)
            SDL_DestroyRenderer(renderer);
        if (window)
            SDL_DestroyWindow(window);
        if (enabled)
            SDL_Quit();
    }
    bool closed()
    {
        if (!enabled)
            return false;
        SDL_Event event;
        while (SDL_PollEvent(&event))
            if (event.type == SDL_QUIT || (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_ESCAPE))
                return true;
        return false;
    }
    void upload(std::size_t index, const mt::DecodedFrame& frame)
    {
        const int w = frame.width, h = frame.height;
        if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || !frame.pixels || frame.byte_size != std::size_t(w) * h * 4)
            throw std::runtime_error("Invalid decoded RGBA frame");
        if (!enabled)
            return;
        if (!window)
        {
            window = SDL_CreateWindow(title.c_str(), SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                      static_cast<int>(640 * textures.size()), 480, SDL_WINDOW_RESIZABLE);
            if (!window)
                throw std::runtime_error(SDL_GetError());
            renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
            if (!renderer)
                throw std::runtime_error(SDL_GetError());
        }
        if (w != widths[index] || h != heights[index])
        {
            if (textures[index])
                SDL_DestroyTexture(textures[index]);
            textures[index] = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, w, h);
            if (!textures[index])
                throw std::runtime_error(SDL_GetError());
            widths[index] = w;
            heights[index] = h;
        }
        if (SDL_UpdateTexture(textures[index], nullptr, frame.pixels.get(), w * 4) != 0)
            throw std::runtime_error(SDL_GetError());
    }
    void report_title(const std::string& value)
    {
        if (window)
            SDL_SetWindowTitle(window, value.c_str());
    }
    std::uint64_t present()
    {
        if (!enabled || !renderer)
            return 0;
        int w, h;
        if (SDL_GetRendererOutputSize(renderer, &w, &h) != 0 || SDL_RenderClear(renderer) != 0)
            throw std::runtime_error(SDL_GetError());
        const int tile = w / static_cast<int>(textures.size());
        for (std::size_t i = 0; i < textures.size(); ++i)
        {
            if (!textures[i])
                continue;
            const double scale = std::min(double(tile) / widths[i], double(h) / heights[i]);
            const int tw = static_cast<int>(widths[i] * scale), th = static_cast<int>(heights[i] * scale);
            SDL_Rect rect{ static_cast<int>(i) * tile + (tile - tw) / 2, (h - th) / 2, tw, th };
            if (SDL_RenderCopy(renderer, textures[i], nullptr, &rect) != 0)
                throw std::runtime_error(SDL_GetError());
        }
        const auto submit = latency::now();
        SDL_RenderPresent(renderer);
        return submit;
    }

private:
    bool enabled;
    std::string title;
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    std::vector<SDL_Texture*> textures;
    std::vector<int> widths, heights;
};
}
int main(int argc, char** argv)
{
    try
    {
#ifdef MEDIA_BRIDGE_GPU
        if (argc == 4 && std::string(argv[1]) == "--gpu-viewer")
            return GpuDisplay::child(std::stoi(argv[2]), std::stoul(argv[3]));
#endif
        std::string url, token_file, plugin_path, publisher = "client-camera", stereo;
        std::vector<std::string> tracks, gpu_steps;
        double seconds = 3600;
        std::string clock_file, profiling = "on";
        bool immediate = false;
        bool headless = false;
        std::string display_mode = "window";
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--help")
            {
                std::cout
                    << "media_bridge_receiver --url tcp://IP:PORT/LOCAL_ID [--transport-plugin /absolute/plugin.so --token-file FILE]\n"
                       "  [--publisher client-camera] [--track NAME ...] [--stereo LEFT,RIGHT] [--seconds 3600] [--headless]\n"
                       "  [--display window|gpu|gpu-ipc|xr] [--immediate-playout] [--clock-file PATH] [--profiling on|off|verbose]\n"
                       "  [--gpu-step [TRACK:]NAME[=ARGS] ...] (host processing after decode)\n"
                       "GPU modes use NVDEC and device NV12; default window uses CPU RGBA. XR requires an XR-enabled build and exactly two stereo tracks.\n";
                return 0;
            }
            if (arg == "--immediate-playout")
            {
                immediate = true;
                continue;
            }
            if (arg == "--headless")
            {
                headless = true;
                continue;
            }
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + arg);
            const std::string value = argv[i];
            if (arg == "--url")
                url = value;
            else if (arg == "--transport-plugin")
                plugin_path = value;
            else if (arg == "--token-file")
                token_file = value;
            else if (arg == "--publisher")
                publisher = value;
            else if (arg == "--track")
                tracks.push_back(value);
            else if (arg == "--stereo")
                stereo = value;
            else if (arg == "--display")
                display_mode = value;
            else if (arg == "--profiling")
                profiling = value;
            else if (arg == "--gpu-step")
                gpu_steps.push_back(value);
            else if (arg == "--clock-file")
                clock_file = value;
            else if (arg == "--seconds")
            {
                std::size_t used = 0;
                seconds = std::stod(value, &used);
                if (used != value.size() || !std::isfinite(seconds) || seconds <= 0 || seconds > 3600)
                    throw std::invalid_argument("seconds must be in (0,3600]");
            }
            else
                throw std::invalid_argument("Unknown argument: " + arg);
        }
        if (profiling != "on" && profiling != "off" && profiling != "verbose")
            throw std::invalid_argument("--profiling must be on, off or verbose");
        if (tracks.empty())
            tracks.push_back("cam");
        if (tracks.size() > 8 || std::set<std::string>(tracks.begin(), tracks.end()).size() != tracks.size() ||
            std::any_of(tracks.begin(), tracks.end(), [](const auto& t) { return t.empty(); }))
            throw std::invalid_argument("Select between one and eight unique tracks");
        std::optional<std::pair<std::size_t, std::size_t>> eyes;
        if (!stereo.empty())
        {
            const auto comma = stereo.find(',');
            if (comma == std::string::npos || stereo.find(',', comma + 1) != std::string::npos)
                throw std::invalid_argument("--stereo requires LEFT,RIGHT track names");
            auto left = std::find(tracks.begin(), tracks.end(), stereo.substr(0, comma));
            auto right = std::find(tracks.begin(), tracks.end(), stereo.substr(comma + 1));
            if (left == tracks.end() || right == tracks.end() || left == right)
                throw std::invalid_argument("Both stereo eyes must be distinct selected tracks");
            eyes = { left - tracks.begin(), right - tracks.begin() };
        }
        const bool gpu = display_mode == "gpu" || display_mode == "gpu-ipc";
        if (!gpu_steps.empty() && !gpu)
            throw std::invalid_argument("Host --gpu-step requires --display gpu or gpu-ipc");
#ifndef MEDIA_BRIDGE_HOST_PROCESSING
        if (!gpu_steps.empty())
            throw std::invalid_argument("Configure MEDIA_BRIDGE_HOST_PROCESSING=ON for host --gpu-step");
#else
        std::vector<camera_bridge::GpuStepOption> options;
        for (const auto& spec : gpu_steps)
        {
            auto option = camera_bridge::parse_gpu_step_option(spec);
            if (!option)
                throw std::invalid_argument("Invalid GPU processing step: " + spec);
            options.push_back(std::move(*option));
        }
        if (const auto* unknown = camera_bridge::gpu_step_for_unknown_stream(options, tracks))
            throw std::invalid_argument("Unknown GPU processing track: " + unknown->stream);
        if (const auto* shared = camera_bridge::gpu_step_shared_between_cameras(options, tracks.size()))
            throw std::invalid_argument("Per-camera GPU step must name a track: " + shared->spec);
        std::vector<std::unique_ptr<GpuProcessor>> processors;
        for (const auto& track : tracks)
        {
            auto steps = camera_bridge::gpu_steps_for_stream(options, track);
            processors.push_back(steps.empty() ? nullptr : std::make_unique<GpuProcessor>(std::move(steps)));
        }
#endif
        if (headless && gpu)
            throw std::invalid_argument("GPU display requires a visible window");
#ifndef MEDIA_BRIDGE_GPU
        if (gpu)
            throw std::invalid_argument("Configure MEDIA_BRIDGE_GPU=ON for GPU display");
#endif
        if (display_mode != "window" && display_mode != "xr" && !gpu)
            throw std::invalid_argument("--display must be window or xr, or gpu/gpu-ipc in a GPU build");
        const bool xr = display_mode == "xr";
        if (xr && (headless || !eyes || tracks.size() != 2))
            throw std::invalid_argument(
                "--display xr requires exactly two tracks and --stereo LEFT,RIGHT; omit --headless");
#ifndef MEDIA_BRIDGE_XR
        if (xr)
            throw std::invalid_argument("XR display is not built; configure BUILD_VIZ=ON and BUILD_MEDIA_BRIDGE_XR=ON");
#endif
        if (url.empty() || (!plugin_path.empty() && token_file.empty()) || publisher.empty())
            throw std::invalid_argument("Supply URL and publisher; external plugins also require a token file");
        std::string token;
        if (!token_file.empty())
        {
            std::ifstream input(token_file);
            if (!input)
                throw std::runtime_error("Cannot open token file");
            token.assign(std::istreambuf_iterator<char>(input), {});
            while (!token.empty() && (token.back() == '\n' || token.back() == '\r'))
                token.pop_back();
            if (token.empty())
                throw std::runtime_error("Empty token file");
        }
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
#ifdef MEDIA_BRIDGE_XR
        // Initialize the runtime before subscribing so headset startup does not age queued frames.
        std::unique_ptr<XrDisplay> xr_display;
        std::optional<std::pair<mt::DecodedFrame, mt::DecodedFrame>> xr_pair;
        if (xr)
            xr_display = std::make_unique<XrDisplay>();
#endif
#ifdef MEDIA_BRIDGE_GPU
        std::unique_ptr<GpuDisplay> gpu_display;
        if (gpu)
            gpu_display = std::make_unique<GpuDisplay>(tracks, display_mode == "gpu-ipc");
#endif
        latency::Report latency_report(clock_file, profiling != "off");
        mt::Provider plugin(plugin_path);
        struct Track
        {
            std::shared_ptr<mt::Subscriber> reader;
            std::deque<mt::DecodedFrame> pending;
            Clock::time_point last_frame = Clock::now();
            Clock::time_point last_shown{};
            double max_update_gap_ms = 0;
            std::uint64_t received = 0, shown = 0, metadata = 0, previous = 0, pairing_dropped = 0;
            bool ended = false;
        };
        std::vector<Track> channels;
        for (const auto& name : tracks)
            channels.push_back({ plugin.subscriber({ url, token, immediate, gpu }, publisher, name) });
        Display display(!headless && !xr && !gpu, tracks);
        const auto logger = isaaccapture::Logger::get("isaaccapture.media_bridge.receiver");
        logger->info("Receiving {} tracks: display={}; latency reporting={}", tracks.size(), display_mode, profiling);
        const auto start = Clock::now();
        auto report = start, last_pair = start;
        std::uint64_t pairs = 0, previous_pairs = 0;
        std::vector<std::optional<mt::DecodedFrame>> presented(tracks.size());
        std::vector<std::uint64_t> paired_at(tracks.size()), processing_begin(tracks.size()),
            processing_end(tracks.size());
        auto show = [&](std::size_t i, std::uint64_t pair_ready)
        {
            paired_at[i] = pair_ready;
#ifdef MEDIA_BRIDGE_HOST_PROCESSING
            if (processors[i])
            {
                processing_begin[i] = latency::now();
                try
                {
                    channels[i].pending.front() = processors[i]->process(channels[i].pending.front());
                }
                catch (const std::exception& error)
                {
                    throw std::runtime_error("GPU processing track '" + tracks[i] + "': " + error.what());
                }
                processing_end[i] = latency::now();
            }
#endif
#ifdef MEDIA_BRIDGE_GPU
            if (gpu_display)
                gpu_display->upload(i, channels[i].pending.front());
            else
#endif
                display.upload(i, channels[i].pending.front());
            const auto now = Clock::now();
            if (channels[i].shown)
            {
                const auto gap = std::chrono::duration<double, std::milli>(now - channels[i].last_shown).count();
                channels[i].max_update_gap_ms = std::max(channels[i].max_update_gap_ms, gap);
                if (gap > 100)
                    logger->debug("Viewer update gap: track={} gap_ms={:.2f}", tracks[i], gap);
            }
            channels[i].last_shown = now;
            presented[i] = channels[i].pending.front();
            channels[i].pending.pop_front();
            ++channels[i].shown;
        };
        while (!stopped && std::chrono::duration<double>(Clock::now() - start).count() < seconds && !display.closed())
        {
#ifdef MEDIA_BRIDGE_GPU
            if (gpu_display && gpu_display->closed())
                break;
#endif
            bool changed = false, finished = false;
            for (std::size_t i = 0; i < channels.size(); ++i)
            {
                auto& channel = channels[i];
                const bool ended = channel.reader->finished();
                if (auto event = channel.reader->take())
                {
                    event->consumer_take_ns = latency::now();
                    ++channel.received;
                    channel.last_frame = Clock::now();
                    if (event->frame_id && event->sender_timestamp_us)
                        ++channel.metadata;
                    if (channel.received == 1)
                        logger->info("First frame: track={} {}x{} sender_metadata={}", tracks[i], event->width,
                                     event->height, channel.metadata == 1);
                    // Decoder drain can emit a frame without metadata; never guess its stereo identity.
                    if (eyes && (i == eyes->first || i == eyes->second) &&
                        (!event->frame_id || !event->sender_timestamp_us))
                    {
                        ++channel.pairing_dropped;
                        continue;
                    }
                    if (channel.pending.size() == 4)
                    {
                        channel.pending.pop_front();
                        ++channel.pairing_dropped;
                    }
                    channel.pending.push_back(std::move(*event));
                    if (!eyes || (i != eyes->first && i != eyes->second))
                    {
                        show(i, latency::now());
                        changed = true;
                    }
                }
                else if (ended)
                    channel.ended = true;
                if (Clock::now() - channel.last_frame > std::chrono::seconds(channel.received ? 15 : 60))
                    throw std::runtime_error((channel.received ? "No video frame for 15 seconds: " :
                                                                 "No initial video frame for 60 seconds: ") +
                                             tracks[i]);
                finished = finished || channel.ended;
            }
            if (eyes)
            {
                auto& left = channels[eyes->first];
                auto& right = channels[eyes->second];
                while (!left.pending.empty() && !right.pending.empty())
                {
                    const auto match = stereo_match(left.pending.front(), right.pending.front());
                    if (match == StereoMatch::Pair)
                    {
                        const auto pair_ready = latency::now();
#ifdef MEDIA_BRIDGE_XR
                        if (xr_display)
                            xr_pair = std::make_pair(left.pending.front(), right.pending.front());
#endif
                        show(eyes->first, pair_ready);
                        show(eyes->second, pair_ready);
                        changed = true;
                        ++pairs;
                        last_pair = Clock::now();
                    }
                    else if (match == StereoMatch::DropLeft)
                    {
                        left.pending.pop_front();
                        ++left.pairing_dropped;
                    }
                    else if (match == StereoMatch::DropRight)
                    {
                        right.pending.pop_front();
                        ++right.pairing_dropped;
                    }
                    else
                    {
                        left.pending.pop_front();
                        right.pending.pop_front();
                        ++left.pairing_dropped;
                        ++right.pairing_dropped;
                    }
                }
                if (Clock::now() - last_pair > std::chrono::seconds(pairs ? 15 : 60))
                    throw std::runtime_error(
                        "Timed out waiting for a matching stereo pair; select eyes from the same camera group");
            }
            auto record_submission = [&](std::uint64_t submit)
            {
                for (std::size_t i = 0; i < presented.size(); ++i)
                    if (presented[i])
                    {
                        latency_report.add(tracks[i], *presented[i], presented[i]->consumer_take_ns, paired_at[i],
                                           submit, processing_begin[i], processing_end[i]);
                        presented[i].reset();
                    }
            };
            if (changed && !xr)
            {
                std::uint64_t submit = 0;
#ifdef MEDIA_BRIDGE_GPU
                if (gpu_display)
                {
                    submit = gpu_display->present();
                    if (gpu_display->closed())
                        stopped = true;
                }
                else
#endif
                    submit = display.present();
                if (!stopped && submit)
                    record_submission(submit);
            }
#ifdef MEDIA_BRIDGE_XR
            // OpenXR must be serviced at headset cadence, even without a new camera pair.
            if (xr_display)
            {
                if (xr_pair)
                {
                    xr_display->upload(xr_pair->first, xr_pair->second);
                    xr_pair.reset();
                }
                if (const auto submit = xr_display->present())
                    record_submission(submit);
                if (xr_display->closed())
                {
                    stopped = true;
                    break;
                }
            }
#endif
            if (finished)
            {
                logger->info("A selected video track ended");
                break;
            }
            latency_report.update();
            const auto now = Clock::now();
            if (now - report >= std::chrono::seconds(5))
            {
                for (std::size_t i = 0; i < channels.size(); ++i)
                {
                    auto& c = channels[i];
                    const auto stats = c.reader->stats();
                    logger->info(
                        "track={} received={} shown={} interval_fps={:.1f} metadata={} app_overwritten={} pairing_dropped={} decoder={} max_update_gap_ms={:.2f}",
                        tracks[i], c.received, c.shown,
                        (c.shown - c.previous) / std::chrono::duration<double>(now - report).count(), c.metadata,
                        stats.overwritten, c.pairing_dropped, stats.decoder, c.max_update_gap_ms);
                    c.previous = c.shown;
                    c.max_update_gap_ms = 0;
                }
                if (eyes)
                    logger->info("Stereo pairs={} interval_fps={:.1f}", pairs,
                                 (pairs - previous_pairs) / std::chrono::duration<double>(now - report).count());
                if (profiling != "off")
                {
                    std::ostringstream text;
                    const auto capabilities = plugin.capabilities();
                    const std::string reason =
                        headless ?
                            "no viewer submission in headless mode" :
                        capabilities && !capabilities->supports(mt::Capability::VideoTimingReceive) ?
                            "selected transport does not provide receive timing; stock LiveKit requires the RTP receive adapter (no SDK patches needed)" :
                            "";
                    if (profiling == "verbose")
                        text << "Path: display=" << display_mode << "; pair-ready -> submit includes display preparation"
                             << (display_mode == "gpu-ipc" ?
                                     " and CUDA IPC handoff; IPC sub-stages are not separately instrumented" :
                                     "")
                             << ". Stage means sum to TOTAL for the same qualified frames; p95 values do not.\n";
                    const auto title = latency_report.print(text, profiling == "verbose", reason);
                    display.report_title(title);
#ifdef MEDIA_BRIDGE_GPU
                    if (gpu_display)
                        gpu_display->report_title(title);
#endif
                    logger->info("{}", text.str());
                }
                previous_pairs = pairs;
                report = now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (std::size_t i = 0; i < channels.size(); ++i)
        {
            const auto& c = channels[i];
            if (!c.shown && !stopped)
                throw std::runtime_error("No displayed frames: " + tracks[i]);
            logger->info("Finished: track={} received={} shown={} metadata={} pairing_dropped={}", tracks[i],
                         c.received, c.shown, c.metadata, c.pairing_dropped);
        }
        if (eyes)
            logger->info("Finished: stereo_pairs={}", pairs);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Media bridge receiver: " << e.what() << '\n';
        return 1;
    }
}
