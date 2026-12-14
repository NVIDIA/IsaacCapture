// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <camera_synthetic/synthetic_backend.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace core::camera;

namespace
{

constexpr std::string_view USAGE =
    "Usage: camera_bench [--group=ID] [--frames=N] [--window=N] [--order=newest|in_order] [--check-synthetic]\n"
    "                    [--endpoint=PATH | --instance=NAME]\n"
    "\n"
    "Reads one group from a running camera plugin and prints where each frame set spent its time.\n"
    "It finds the plugin that publishes the group among this user's camera plugins. Without\n"
    "--group it lists what they publish, and on which endpoint.\n"
    "  --endpoint=PATH     read from the plugin on this socket file, instead of looking for one\n"
    "  --instance=NAME     read from the plugin with this instance name, instead of looking for one\n"
    "  --frames=N          frame sets to read (default 300)\n"
    "  --window=N          frame sets held for this reader at a time (default 1)\n"
    "  --order=...         newest skips to the latest frame set, in_order reads every one\n"
    "  --check-synthetic   check every byte of every image against the synthetic backend's pattern\n";

// How long this reader waits for a frame set before it gives up on the camera.
constexpr std::chrono::seconds FRAME_TIMEOUT(5);

std::optional<std::string_view> flag_value(std::string_view arg, std::string_view name)
{
    if (arg.starts_with(name) && arg.size() > name.size() && arg[name.size()] == '=')
    {
        return arg.substr(name.size() + 1);
    }
    return std::nullopt;
}

// The value of a flag that names something. Given without one, the flag is a mistake, not a
// flag that was left out.
std::string named_by(std::string_view flag, std::string_view value)
{
    if (value.empty())
    {
        throw std::invalid_argument(std::string(flag) + " is given without a value");
    }
    return std::string(value);
}

std::uint32_t number_of(std::string_view flag, std::string_view text)
{
    std::uint32_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size() || value == 0)
    {
        throw std::invalid_argument(std::string(flag) + " takes a whole number above zero, not '" + std::string(text) +
                                    "'");
    }
    return value;
}

struct Arguments
{
    PluginLocation plugin;
    std::string group;
    std::uint32_t frames = 300;
    ReaderOptions options;
    bool check_synthetic = false;
    bool help = false;
};

Arguments parse(int argc, char** argv)
{
    Arguments arguments;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h")
        {
            arguments.help = true;
        }
        else if (arg == "--check-synthetic")
        {
            arguments.check_synthetic = true;
        }
        else if (const auto endpoint = flag_value(arg, "--endpoint"))
        {
            arguments.plugin.endpoint = named_by("--endpoint", *endpoint);
        }
        else if (const auto instance = flag_value(arg, "--instance"))
        {
            arguments.plugin.instance = named_by("--instance", *instance);
        }
        else if (const auto group = flag_value(arg, "--group"))
        {
            arguments.group = named_by("--group", *group);
        }
        else if (const auto frames = flag_value(arg, "--frames"))
        {
            arguments.frames = number_of("--frames", *frames);
        }
        else if (const auto window = flag_value(arg, "--window"))
        {
            arguments.options.window = number_of("--window", *window);
        }
        else if (const auto order = flag_value(arg, "--order"))
        {
            if (*order != "newest" && *order != "in_order")
            {
                throw std::invalid_argument("--order takes newest or in_order, not '" + std::string(*order) + "'");
            }
            arguments.options.order = *order == "newest" ? DeliveryOrder::NEWEST : DeliveryOrder::IN_ORDER;
        }
        else
        {
            throw std::invalid_argument("unknown argument '" + std::string(arg) + "'");
        }
    }
    if (!arguments.plugin.endpoint.empty() && !arguments.plugin.instance.empty())
    {
        throw std::invalid_argument("--endpoint and --instance both say which plugin to read from; give one");
    }
    return arguments;
}

const char* name_of(const StreamDescription& stream)
{
    switch (stream.pixel_format)
    {
    case PixelFormat::BGRA8:
        return "bgra8";
    case PixelFormat::RGBA8:
        return "rgba8";
    case PixelFormat::NV12:
        return "nv12";
    case PixelFormat::GRAY8:
        return "gray8";
    case PixelFormat::YUYV:
        return "yuyv";
    }
    return "unknown";
}

const char* name_of(core::camera::DistortionModel model)
{
    switch (model)
    {
    case core::camera::DistortionModel::NONE:
        return "no distortion";
    case core::camera::DistortionModel::OPENCV:
        return "OpenCV distortion";
    case core::camera::DistortionModel::FISHEYE:
        return "fisheye distortion";
    case core::camera::DistortionModel::UNKNOWN:
        break;
    }
    return "a distortion this build does not know";
}

const char* name_of(core::camera::Shutter shutter)
{
    switch (shutter)
    {
    case core::camera::Shutter::GLOBAL:
        return "global";
    case core::camera::Shutter::ROLLING:
        return "rolling";
    case core::camera::Shutter::UNKNOWN:
        break;
    }
    return "unknown";
}

const char* name_of(core::camera::CaptureMoment moment)
{
    switch (moment)
    {
    case core::camera::CaptureMoment::EXPOSURE_START:
        return "the start of exposure";
    case core::camera::CaptureMoment::EXPOSURE_MIDDLE:
        return "the middle of exposure";
    case core::camera::CaptureMoment::EXPOSURE_END:
        return "the end of exposure";
    case core::camera::CaptureMoment::READOUT_END:
        return "the end of readout";
    case core::camera::CaptureMoment::UNKNOWN:
        break;
    }
    return "an unknown moment";
}

// `endpoint` is the socket path of the plugin that publishes the group, when it is to be shown.
void print_group(const GroupDescription& group, const std::string& endpoint = {})
{
    std::printf("%s: %zu stream(s)%s%s\n", group.id.c_str(), group.streams.size(), endpoint.empty() ? "" : " on ",
                endpoint.c_str());
    for (const StreamDescription& stream : group.streams)
    {
        std::printf(
            "  %-24s %ux%u %s, %.2f fps, %u slots of %llu bytes%s%s\n", stream.id.c_str(), stream.width, stream.height,
            name_of(stream), stream.frame_rate, stream.slot_count, static_cast<unsigned long long>(stream.slot_bytes),
            stream.memory == core::camera::MemoryKind::CUDA ? ", CUDA memory on " : "",
            stream.memory == core::camera::MemoryKind::CUDA ? core::camera::cuda_device_name(stream.cuda_device).c_str() :
                                                              "");
        if (stream.intrinsics)
        {
            const core::camera::Intrinsics& lens = *stream.intrinsics;
            std::printf("  %-24s lens fx %.2f fy %.2f cx %.2f cy %.2f, %s\n", "", lens.fx, lens.fy, lens.cx, lens.cy,
                        name_of(lens.distortion_model));
        }
        if (stream.pose)
        {
            std::printf("  %-24s at %.4f %.4f %.4f m\n", "", stream.pose->position[0], stream.pose->position[1],
                        stream.pose->position[2]);
        }
        if (stream.shutter != core::camera::Shutter::UNKNOWN ||
            stream.capture_moment != core::camera::CaptureMoment::UNKNOWN)
        {
            std::printf("  %-24s %s shutter, capture time at %s\n", "", name_of(stream.shutter),
                        name_of(stream.capture_moment));
        }
    }
    if (group.imu)
    {
        std::printf(
            "  %-24s %.0f samples per second, %u kept\n", "inertial sensor", group.imu->rate, group.imu->capacity);
    }
}

std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// One step of a frame set's way from the sensor to this reader.
struct Stage
{
    const char* name;
    std::vector<std::int64_t> nanoseconds;

    // Skips a step whose start or end the camera did not report.
    void add(std::int64_t from, std::int64_t to)
    {
        if (from != TIME_UNKNOWN && to != TIME_UNKNOWN)
        {
            nanoseconds.push_back(to - from);
        }
    }

    void print()
    {
        if (nanoseconds.empty())
        {
            std::printf("  %-22s not reported by this camera\n", name);
            return;
        }
        std::sort(nanoseconds.begin(), nanoseconds.end());
        const auto at = [&](double fraction) {
            return nanoseconds[static_cast<std::size_t>(fraction * static_cast<double>(nanoseconds.size() - 1))] / 1000.0;
        };
        std::printf("  %-22s %10.1f %10.1f %10.1f %10.1f\n", name, at(0.5), at(0.9), at(0.99), at(1.0));
    }
};

// Whether every byte of the image is what the synthetic backend wrote for its frame number.
// An image in CUDA memory is copied to `scratch` to be looked at.
bool is_synthetic(const ImageView& image, std::size_t stream, std::vector<std::byte>& scratch)
{
    std::span<const std::byte> pixels = image.data;
    if (image.stream->memory == core::camera::MemoryKind::CUDA)
    {
        scratch.resize(image.stream->slot_bytes);
        core::camera::copy_from_cuda(image.stream->cuda_device, scratch, image.cuda_plane(0)); // the slot's start
        pixels = scratch;
    }
    const std::uint64_t frame = plugins::camera_synthetic::synthetic_frame_number(pixels);
    const std::byte fill = plugins::camera_synthetic::synthetic_fill(frame, stream);
    const auto rest = pixels.subspan(std::min(pixels.size(), sizeof(frame)));
    return image.info.device_frame_id == frame &&
           std::all_of(rest.begin(), rest.end(), [fill](std::byte value) { return value == fill; });
}

int run(const Arguments& arguments)
{
    if (arguments.group.empty())
    {
        const std::vector<GroupListing> listings = CameraReader::list(arguments.plugin);
        for (const GroupListing& listing : listings)
        {
            if (listing.unsupported.empty())
            {
                print_group(listing.group, listing.endpoint);
            }
            else
            {
                std::printf("%s: on %s, cannot be read by this build: %s\n", listing.group.id.c_str(),
                            listing.endpoint.c_str(), listing.unsupported.c_str());
            }
        }
        if (listings.empty())
        {
            std::printf("no camera plugin of this user answered with a group\n");
        }
        return 0;
    }

    CameraReader reader = CameraReader::open(arguments.group, arguments.options, arguments.plugin);
    print_group(reader.group());

    std::array<Stage, 5> stages = { { { "capture -> sdk ready", {} },
                                      { "sdk ready -> published", {} },
                                      { "published -> sent", {} },
                                      { "sent -> reader", {} },
                                      { "capture -> reader", {} } } };
    std::uint64_t skipped = 0;
    std::uint64_t corrupt = 0;
    std::uint64_t samples = 0; // of the inertial sensor: the ones that came with the frame sets
    std::uint64_t samples_lost = 0;
    std::vector<std::byte> scratch;
    const std::int64_t started = now_ns();
    for (std::uint32_t i = 0; i < arguments.frames; ++i)
    {
        const std::optional<FrameSet> frames = reader.next(FRAME_TIMEOUT);
        const std::int64_t received = now_ns();
        if (!frames)
        {
            std::fprintf(stderr, "camera_bench: no frame set from '%s' for %lld seconds\n", arguments.group.c_str(),
                         static_cast<long long>(FRAME_TIMEOUT.count()));
            return 1;
        }
        const FrameTimeline& timeline = frames->timeline();
        // Not the first one: it was published before this reader asked, so its times after
        // that are its age and not a delay.
        if (i > 0)
        {
            stages[0].add(timeline.capture_ns, timeline.sdk_ready_ns);
            stages[1].add(timeline.sdk_ready_ns, timeline.published_ns);
            stages[2].add(timeline.published_ns, timeline.sent_ns);
            stages[3].add(timeline.sent_ns, received);
            stages[4].add(timeline.capture_ns, received);
        }
        skipped += frames->skipped();
        const std::size_t came = frames->imu().size();
        samples += came;
        samples_lost += frames->imu_count() - came;
        if (arguments.check_synthetic)
        {
            for (std::size_t stream = 0; stream < frames->image_count(); ++stream)
            {
                corrupt += is_synthetic(frames->image(stream), stream, scratch) ? 0 : 1;
            }
        }
    }
    const double seconds = static_cast<double>(now_ns() - started) / 1e9;

    std::printf("read %u frame sets in %.2f s (%.1f per second), skipped %llu\n", arguments.frames, seconds,
                arguments.frames / seconds, static_cast<unsigned long long>(skipped));
    std::printf("  %-22s %10s %10s %10s %10s   (microseconds)\n", "", "p50", "p90", "p99", "max");
    for (Stage& stage : stages)
    {
        stage.print();
    }
    if (reader.group().imu)
    {
        std::printf("inertial sensor: %llu samples with the frame sets, %llu lost\n",
                    static_cast<unsigned long long>(samples), static_cast<unsigned long long>(samples_lost));
    }
    if (arguments.check_synthetic)
    {
        std::printf("synthetic pattern: %llu image(s) did not match\n", static_cast<unsigned long long>(corrupt));
    }
    return corrupt == 0 ? 0 : 1;
}

} // namespace

// Everything this tool prints is its result or its usage, for a terminal; it logs nothing.
int main(int argc, char** argv)
{
    Arguments arguments;
    try
    {
        arguments = parse(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::cerr << "camera_bench: " << error.what() << "\n\n" << USAGE;
        return 2;
    }
    if (arguments.help)
    {
        std::cout << USAGE;
        return 0;
    }
    try
    {
        return run(arguments);
    }
    catch (const std::exception& error)
    {
        std::cerr << "camera_bench: " << error.what() << "\n";
        return 1;
    }
}
