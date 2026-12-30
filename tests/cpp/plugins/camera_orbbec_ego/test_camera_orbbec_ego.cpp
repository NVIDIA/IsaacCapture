// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/calibration.hpp>
#include <camera/camera_host.hpp>
#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#include <camera_orbbec_ego/ego_backend.hpp>
#include <camera_orbbec_ego/stereo_pairs.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#ifdef ORBBEC_EGO_HAS_NVJPEG
#    include <camera_orbbec_ego/gpu_decoder.hpp>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace camera_plugin_test_support;
using namespace core::camera;
using namespace plugins::camera_orbbec_ego;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

TEST_CASE("EGO validates every camera before opening the SDK", "[unit][camera_orbbec_ego]")
{
    const auto backend = ego_backend();
    REQUIRE(backend.name == "orbbec_ego");
    REQUIRE(settings_for(parse_camera_argument("head:fps=1", backend.name)).fps == 1);
    REQUIRE(settings_for(parse_camera_argument("head:fps=30", backend.name)).fps == 30);
    for (const auto* option : { "widht=200",
                                "imu=60",
                                "width=11",
                                "height=0",
                                "fps=none",
                                "fps=0",
                                "fps=31",
                                "fps=60",
                                "fps=120",
                                "gain=-1",
                                "exposure=2147483648",
                                "white_balance=3.5",
                                "brightness=-1",
                                "contrast=1.5",
                                "saturation=2147483648",
                                "sharpness=high",
                                "power_frequency=4",
                                "power_frequency=50",
                                "auto_exposure=maybe",
                                "auto_white_balance=2",
                                "auto_exposure=true,gain=1024",
                                "exposure=300,auto_exposure=true",
                                "white_balance=5000,auto_white_balance=true",
                                "memory=disk",
                                "gpu=0",
                                "gpu=0,memory=host",
                                "gpu=256,memory=gpu" })
    {
        const std::array cameras{ parse_camera_argument("head", backend.name),
                                  parse_camera_argument(std::string("other:") + option, backend.name) };
        REQUIRE_THROWS_WITH(
            backend.open(cameras), ContainsSubstring("other") &&
                                       ContainsSubstring(std::string(option).substr(0, std::string(option).find('='))));
    }
    const std::array duplicates{ parse_camera_argument("one:device=X", backend.name),
                                 parse_camera_argument("two:device=X", backend.name) };
    REQUIRE_THROWS_WITH(backend.open(duplicates), ContainsSubstring("X"));
}

TEST_CASE("EGO rejects duplicate camera ids before selecting a device", "[unit][camera_orbbec_ego]")
{
    const auto backend = ego_backend();
    for (const auto* second : { "head:device=B", "head" })
    {
        const std::array cameras{ parse_camera_argument("head:device=A,calibration=a.yaml", backend.name),
                                  parse_camera_argument(second, backend.name) };
        REQUIRE_THROWS_WITH(backend.open(cameras), ContainsSubstring("head") && ContainsSubstring("twice"));
    }
}

TEST_CASE("EGO refuses an unavailable GPU before opening the SDK", "[unit][camera_orbbec_ego]")
{
    const auto missing = cuda_unavailable().empty() ? cuda_device_count() : 0;
    const std::array cameras{ parse_camera_argument("head:memory=gpu,gpu=" + std::to_string(missing), "orbbec_ego") };
    REQUIRE_THROWS_AS(ego_backend().open(cameras), std::invalid_argument);
}

TEST_CASE("EGO describes a stereo NV12 group and an optional IMU", "[unit][camera_orbbec_ego]")
{
    const auto defaults = settings_for(parse_camera_argument("head", "orbbec_ego")).describe("head");
    REQUIRE_FALSE(defaults.imu);
    REQUIRE(defaults.streams.size() == 2);
    REQUIRE(defaults.streams[0].id == "head/left");
    REQUIRE(defaults.streams[1].id == "head/right");
    for (const auto& stream : defaults.streams)
    {
        REQUIRE(stream.pixel_format == PixelFormat::NV12);
        REQUIRE(stream.memory == MemoryKind::HOST);
        REQUIRE(stream.frame_rate == 30);
        REQUIRE(stream.plane_count == 2);
        REQUIRE(stream.planes[0].stride_bytes == 1600);
        REQUIRE(stream.planes[1].stride_bytes == 1600);
        REQUIRE(stream.planes[1].offset_bytes == 1600 * 1300);
        REQUIRE(stream.slot_bytes == 1600 * 1300 * 3 / 2);
        REQUIRE_FALSE(stream.intrinsics);
    }
    const auto settings =
        settings_for(parse_camera_argument("head:device=X,height=1200,imu=400,memory=host", "orbbec_ego"));
    REQUIRE(settings.device == "X");
    auto group = settings.describe("head");
    REQUIRE_FALSE(group.streams[0].on_gpu());
    REQUIRE(group.imu->rate == 400);
    REQUIRE(group.streams[1].height == 1200);
    group.imu->capacity = 400;
    for (auto& stream : group.streams)
        stream.slot_count = 4;
    REQUIRE(problem_with(group).empty());
}

TEST_CASE("EGO places both NV12 streams on the selected GPU", "[gpu][camera_orbbec_ego]")
{
    if (!cuda_unavailable().empty())
        SKIP(cuda_unavailable());
    const auto check_gpu = [](const std::string& argument, std::uint32_t index)
    {
        const auto group = settings_for(parse_camera_argument(argument, "orbbec_ego")).describe("head");
        const auto device = cuda_device_uuid(index);
        REQUIRE(group.imu);
        REQUIRE(group.imu->rate == 400);
        REQUIRE(group.streams.size() == 2);
        for (const auto& stream : group.streams)
        {
            REQUIRE(stream.on_gpu());
            REQUIRE(stream.cuda_device == device);
            REQUIRE(stream.pixel_format == PixelFormat::NV12);
            REQUIRE(stream.plane_count == 2);
            REQUIRE(stream.planes[1].offset_bytes == 1600 * 1300);
            REQUIRE(stream.slot_bytes == 1600 * 1300 * 3 / 2);
        }
    };
    check_gpu("head:memory=gpu,imu=400", 0);
    const auto index = cuda_device_count() - 1;
    check_gpu("head:memory=gpu,imu=400,gpu=" + std::to_string(index), index);
}

#if defined(ORBBEC_EGO_HAS_NVJPEG) || defined(ORBBEC_EGO_HAS_LIBYUV)
// One baseline JPEG MCU. With a DC quantizer of 128, a unit DC coefficient shifts the block by 16.
static std::vector<std::uint8_t> test_jpeg(std::uint8_t width, std::uint8_t sampling)
{
    std::vector<std::uint8_t> data{ 0xff, 0xd8, 0xff, 0xdb, 0, 67, 0 };
    data.insert(data.end(), 64, 128);
    data.insert(data.end(), { 0xff, 0xc0, 0, 17, 8, 0, 8, 0, width, 3, 1, sampling, 0, 2, 0x11, 0, 3, 0x11, 0 });
    // Single-symbol Huffman tables for a two-bit DC difference and end of block.
    data.insert(data.end(), { 0xff, 0xc4, 0, 38, 0, 1 });
    data.insert(data.end(), 15, 0);
    data.insert(data.end(), { 2, 0x10, 1 });
    data.insert(data.end(), 16, 0);
    data.insert(data.end(), { 0xff, 0xda, 0, 12, 3, 1, 0, 2, 0, 3, 0, 0, 63, 0 });
    data.push_back(0x06); // Y differences -3, +3.
    if (sampling == 0x22)
        data.push_back(0x06); // 4:2:0 pads the MCU with a second row of Y blocks.
    data.insert(data.end(), { 0x24, 0xff, 0xd9 }); // Cb -2, Cr +2.
    return data;
}

static void require_nv12_blocks(std::span<const std::byte> pixels, int tolerance)
{
    REQUIRE(pixels.size() == 16 * 8 * 3 / 2);
    for (std::size_t i = 0; i < pixels.size(); ++i)
    {
        const int expected = i < 16 * 8 ? (i % 16 < 8 ? 80 : 128) : (i % 2 == 0 ? 96 : 160);
        CAPTURE(i);
        REQUIRE(std::abs(std::to_integer<int>(pixels[i]) - expected) <= tolerance);
    }
}
#endif

#ifdef ORBBEC_EGO_HAS_LIBYUV
TEST_CASE("EGO decodes 4:2:2 JPEG within the host NV12 slot", "[unit][camera_orbbec_ego]")
{
    using plugins::camera_orbbec_ego::detail::decode_host;
    const auto group = settings_for(parse_camera_argument("head:width=16,height=8", "orbbec_ego")).describe("head");
    const auto& stream = group.streams.front();
    const auto jpeg = test_jpeg(16, 0x21);
    constexpr std::byte guard{ 0xa5 };
    std::vector<std::byte> storage(stream.slot_bytes + 2, guard);
    const auto slot = std::span{ storage }.subspan(1, stream.slot_bytes);

    REQUIRE_THROWS_AS(decode_host(stream, jpeg, slot.first(slot.size() - 1)), std::runtime_error);
    REQUIRE(std::ranges::all_of(storage, [](std::byte value) { return value == guard; }));
    REQUIRE_THROWS_AS(decode_host(stream, std::span{ jpeg }.first(8), slot), std::runtime_error);
    REQUIRE_THROWS_AS(decode_host(stream, test_jpeg(14, 0x21), slot), std::runtime_error);

    decode_host(stream, jpeg, slot);
    require_nv12_blocks(slot, 0);
    REQUIRE(storage.front() == guard);
    REQUIRE(storage.back() == guard);
}
#endif

#ifdef ORBBEC_EGO_HAS_NVJPEG
TEST_CASE("EGO decodes 4:2:2 JPEG into NV12 on the selected GPU", "[gpu][camera_orbbec_ego]")
{
    if (!cuda_unavailable().empty())
        SKIP(cuda_unavailable());
    const auto index = cuda_device_count() - 1;
    const auto config =
        parse_camera_argument("head:width=16,height=8,memory=gpu,gpu=" + std::to_string(index), "orbbec_ego");
    const auto group = settings_for(config).describe("head");
    const auto& stream = group.streams.front();
    CudaPool pool(stream.cuda_device, 1, stream.slot_bytes);
    plugins::camera_orbbec_ego::detail::GpuDecoder decoder(stream);

    REQUIRE_FALSE(decoder.decode(test_jpeg(16, 0x22), pool.slot(0)));
    REQUIRE_THROWS_AS(decoder.decode(test_jpeg(14, 0x21), pool.slot(0)), std::runtime_error);
    REQUIRE(decoder.decode(test_jpeg(16, 0x21), pool.slot(0)));
    std::vector<std::byte> pixels(stream.slot_bytes);
    copy_from_cuda(stream.cuda_device, pixels, pool.slot(0));
    require_nv12_blocks(pixels, 1);
}
#endif

namespace
{
struct StereoImage
{
    std::uint64_t index;
    std::uint64_t us;
    std::uint64_t getIndex() const
    {
        return index;
    }
    std::uint64_t getTimeStampUs() const
    {
        return us;
    }
};
using Pairs = plugins::camera_orbbec_ego::detail::StereoPairs<StereoImage>;
} // namespace

TEST_CASE("EGO pairs independent eye sequences by capture time", "[unit][camera_orbbec_ego]")
{
    const auto image = [](std::uint64_t index, std::uint64_t us) { return std::make_shared<StereoImage>(index, us); };
    const auto start = Pairs::Clock::time_point{};
    Pairs pairs(30);

    SECTION("one eye can start ten frames early")
    {
        for (std::uint64_t i = 1; i <= 10; ++i)
            REQUIRE_FALSE(pairs.match({ image(i, i * 33'333), nullptr }, start));
        const auto left = image(11, 366'663);
        const auto right = image(1, 366'680);
        REQUIRE(pairs.match({ left, right }, start) == Pairs::Pair{ left, right });
        REQUIRE(pairs.take_unpaired() == 0);
    }
    SECTION("a missing left image can leave the SDK counters one apart")
    {
        REQUIRE(pairs.match({ image(208, 1'000'000), image(208, 1'000'017) }, start));
        REQUIRE_FALSE(pairs.match({ nullptr, image(209, 1'033'339) }, start));
        const auto next = pairs.match({ image(209, 1'066'640), image(210, 1'066'657) }, start);
        REQUIRE(next);
        REQUIRE((*next)[0]->getIndex() == 209);
        REQUIRE((*next)[1]->getIndex() == 210);
        REQUIRE(pairs.match({ image(210, 1'099'974), image(211, 1'099'991) }, start));
        REQUIRE(pairs.take_unpaired() == 1);
    }
    SECTION("a batch can complete either waiting eye and begin the next pair")
    {
        const auto left = image(1, 10'000);
        const auto right = image(1, 10'010);
        const auto next_left = image(2, 43'333);
        const auto next_right = image(2, 43'350);
        REQUIRE_FALSE(pairs.match({ left, nullptr }, start));
        REQUIRE(pairs.match({ next_left, right }, start) == Pairs::Pair{ left, right });
        REQUIRE(pairs.match({ nullptr, next_right }, start) == Pairs::Pair{ next_left, next_right });
        REQUIRE_FALSE(pairs.match({ nullptr, image(3, 76'680) }, start));
        REQUIRE(pairs.match({ image(3, 76'670), image(4, 110'010) }, start));
        REQUIRE(pairs.match({ image(4, 110'000), nullptr }, start));
        REQUIRE(pairs.take_unpaired() == 0);
    }
    SECTION("at 30 fps the half-frame limit falls between 16666 and 16667 microseconds")
    {
        REQUIRE(pairs.match({ image(1, 10'000), image(1, 26'666) }, start));
        REQUIRE_FALSE(pairs.match({ image(2, 60'000), image(2, 43'333) }, start));
        REQUIRE(pairs.match({ nullptr, image(3, 60'010) }, start));
        REQUIRE(pairs.take_unpaired() == 1);
    }
    SECTION("at 25 fps the window includes exactly 20 milliseconds")
    {
        Pairs slower(25);
        REQUIRE(slower.match({ image(1, 10'000), image(1, 30'000) }, start));
        REQUIRE_FALSE(slower.match({ image(2, 50'000), image(2, 70'001) }, start));
    }
    SECTION("invalid, repeated and backwards timestamps cannot displace a waiting image")
    {
        REQUIRE(pairs.match({ image(1, 10'000), image(1, 10'017) }, start));
        const auto left = image(2, 43'333);
        REQUIRE_FALSE(pairs.match({ left, nullptr }, start));
        REQUIRE_FALSE(pairs.match({ image(3, 0), image(2, std::numeric_limits<std::uint64_t>::max()) }, start));
        REQUIRE_FALSE(pairs.match({ image(4, 43'333), image(3, 9'999) }, start));
        const auto right = image(4, 43'350);
        REQUIRE(pairs.match({ nullptr, right }, start) == Pairs::Pair{ left, right });
        REQUIRE(pairs.take_unpaired() == 4);
    }
}

TEST_CASE("EGO counts discarded images only after the first stereo pair", "[unit][camera_orbbec_ego]")
{
    const auto image = [](std::uint64_t capture) { return std::make_shared<StereoImage>(capture, capture * 33'333); };
    const auto start = Pairs::Clock::time_point{};
    Pairs pairs(30);

    REQUIRE_FALSE(pairs.match({ image(1), nullptr }, start));
    REQUIRE(pairs.match({ image(2), image(2) }, start));
    REQUIRE(pairs.take_unpaired() == 0);

    SECTION("either eye can arrive first and waiting is not a drop")
    {
        const auto left = image(3);
        const auto right = image(3);
        REQUIRE_FALSE(pairs.match({ nullptr, right }, start));
        REQUIRE(pairs.match({ left, nullptr }, start) == Pairs::Pair{ left, right });
        REQUIRE_FALSE(pairs.match({ image(4), nullptr }, start));
        REQUIRE(pairs.match({ nullptr, image(4) }, start));
        REQUIRE(pairs.match({ image(5), image(5) }, start));
        REQUIRE(pairs.take_due(start + 60s) == 0);
        REQUIRE_FALSE(pairs.match({ nullptr, image(6) }, start + 61s));
        REQUIRE(pairs.take_unpaired() == 0);
    }
    SECTION("a replacement and a late partner each count once")
    {
        REQUIRE_FALSE(pairs.match({ image(3), nullptr }, start));
        REQUIRE_FALSE(pairs.match({ image(4), nullptr }, start));
        REQUIRE_FALSE(pairs.match({ nullptr, image(3) }, start));
        REQUIRE(pairs.match({ nullptr, image(4) }, start));
        REQUIRE(pairs.take_due(start + 9999ms) == 0);
        REQUIRE(pairs.take_due(start + 10s) == 2);
        REQUIRE(pairs.take_due(start + 10s) == 0);

        REQUIRE_FALSE(pairs.match({ nullptr, image(5) }, start + 11s));
        REQUIRE(pairs.match({ image(6), image(6) }, start + 11s));
        REQUIRE(pairs.take_due(start + 19s) == 0);
        REQUIRE(pairs.take_due(start + 20s) == 1);
        REQUIRE(pairs.take_unpaired() == 0);
    }
    SECTION("stopping reports only confirmed drops and reopening starts fresh")
    {
        REQUIRE_FALSE(pairs.match({ image(3), image(4) }, start + 1s));
        REQUIRE(pairs.take_unpaired() == 1);
        REQUIRE(pairs.take_unpaired() == 0);
        Pairs reopened(30);
        REQUIRE_FALSE(reopened.match({ image(1), nullptr }, start + 2s));
        REQUIRE(reopened.match({ image(2), image(2) }, start + 2s));
        REQUIRE(reopened.take_unpaired() == 0);
    }
}

TEST_CASE("EGO changes only requested controls and selects manual mode for explicit values", "[unit][camera_orbbec_ego]")
{
    const auto defaults = settings_for(parse_camera_argument("head", "orbbec_ego"));
    REQUIRE_FALSE(defaults.auto_exposure.has_value());
    REQUIRE_FALSE(defaults.exposure);
    REQUIRE_FALSE(defaults.gain);
    REQUIRE_FALSE(defaults.auto_white_balance.has_value());
    REQUIRE_FALSE(defaults.white_balance);
    REQUIRE_FALSE(defaults.brightness);
    REQUIRE_FALSE(defaults.contrast);
    REQUIRE_FALSE(defaults.saturation);
    REQUIRE_FALSE(defaults.sharpness);
    REQUIRE_FALSE(defaults.power_frequency);

    const auto manual =
        settings_for(parse_camera_argument("head:exposure=1000,gain=1200,white_balance=4500", "orbbec_ego"));
    REQUIRE(manual.auto_exposure == false);
    REQUIRE(manual.exposure == 1000);
    REQUIRE(manual.gain == 1200);
    REQUIRE(manual.auto_white_balance == false);
    REQUIRE(manual.white_balance == 4500);

    const auto mixed = settings_for(parse_camera_argument("head:gain=0,auto_white_balance=true", "orbbec_ego"));
    REQUIRE(mixed.gain == 0);
    REQUIRE(mixed.auto_exposure == false);
    REQUIRE_FALSE(mixed.exposure);
    REQUIRE(mixed.auto_white_balance == true);
    REQUIRE_FALSE(mixed.white_balance);
}

TEST_CASE("EGO image adjustments leave exposure and white balance modes alone", "[unit][camera_orbbec_ego]")
{
    const auto settings = settings_for(parse_camera_argument(
        "head:brightness=11,contrast=51,saturation=65,sharpness=25,power_frequency=0", "orbbec_ego"));
    REQUIRE(settings.brightness == 11);
    REQUIRE(settings.contrast == 51);
    REQUIRE(settings.saturation == 65);
    REQUIRE(settings.sharpness == 25);
    REQUIRE(settings.power_frequency == 0);
    REQUIRE_FALSE(settings.auto_exposure.has_value());
    REQUIRE_FALSE(settings.auto_white_balance.has_value());

    const auto automatic = settings_for(
        parse_camera_argument("head:auto_exposure=true,auto_white_balance=true,power_frequency=3", "orbbec_ego"));
    REQUIRE(automatic.auto_exposure == true);
    REQUIRE(automatic.auto_white_balance == true);
    REQUIRE(automatic.power_frequency == 3);
}

TEST_CASE("EGO skips a busy device only during initial unbound selection", "[unit][camera_orbbec_ego]")
{
    struct Source final : CameraSource
    {
        GroupDescription describe() const override
        {
            return {};
        }
        void start(FrameOutput&) override
        {
        }
        void stop() override
        {
        }
    };
    const std::array serials{ "A", "B" };
    const auto identity_at = [&](std::uint32_t i) { return serials.at(i); };
    std::vector<std::string> attempts;
    const auto open = [&](std::uint32_t, const std::string& serial)
    {
        attempts.push_back(serial);
        if (serial == "A")
            throw std::runtime_error("A busy");
        return std::make_unique<Source>();
    };

    const auto first = open_matching_device("", {}, serials.size(), identity_at, open);
    REQUIRE(first.source);
    REQUIRE(first.absent.empty());
    REQUIRE(attempts == std::vector<std::string>{ "A", "B" });

    attempts.clear();
    const auto pinned = open_matching_device("A", { "A" }, serials.size(), identity_at, open);
    REQUIRE_FALSE(pinned.source);
    REQUIRE(pinned.absent == "A busy");
    REQUIRE(attempts == std::vector<std::string>{ "A" });

    attempts.clear();
    REQUIRE_FALSE(open_matching_device("C", { "C" }, serials.size(), identity_at, open).source);
    REQUIRE(attempts.empty());

    REQUIRE(open_matching_device("", { "A" }, serials.size(), identity_at, open).source);
    REQUIRE(attempts == std::vector<std::string>{ "B" });
}

TEST_CASE("EGO propagates invalid controls without trying another device", "[unit][camera_orbbec_ego]")
{
    const std::array serials{ "A", "B" };
    const auto identity_at = [&](std::uint32_t i) { return serials.at(i); };
    std::vector<std::string> attempts;
    const auto open = [&](std::uint32_t, const std::string& serial) -> std::unique_ptr<CameraSource>
    {
        attempts.push_back(serial);
        throw std::invalid_argument("invalid gain");
    };

    REQUIRE_THROWS_AS(open_matching_device("", {}, serials.size(), identity_at, open), std::invalid_argument);
    REQUIRE(attempts == std::vector<std::string>{ "A" });
}

TEST_CASE("EGO device lenses and stereo pose survive independent calibration errors", "[unit][camera_orbbec_ego]")
{
    auto group = settings_for(parse_camera_argument("head", "orbbec_ego")).describe("head");
    const std::string reference = "calibration_info: {reference_camera: cam_0}\n";
    const std::string cameras = "cameras:\n";
    const std::string lens = R"(    image_width: 1600
    image_height: 1300
    distortion_model: KB
    intrinsics: {fx: 500, fy: 501, cx: 803, cy: 657.25}
    distortion: {k1: 0.1, k2: 0.2, k3: 0.3, k4: 0.4}
)";
    const std::string left = "  - id: cam_0\n" + lens;
    const auto right_with_rotation = [&lens](const std::string& rotation)
    {
        return "  - id: cam_1\n" + lens + "    extrinsics:\n      rotation: " + rotation +
               "\n      translation: [-120, 0, 0]\n";
    };
    const auto right = right_with_rotation("[[1, 0, 0], [0, 1, 0], [0, 0, 1]]");
    SECTION("inverting a quarter turn about Z also rotates the baseline")
    {
        const auto rotated = right_with_rotation("[[0, -1, 0], [1, 0, 0], [0, 0, 1]]");
        REQUIRE(parse_stereo_calibration(reference + cameras + left + rotated, group).empty());
        const auto& pose = group.streams[1].pose.value();
        REQUIRE(pose.position == std::array{ 0.0, -0.12, 0.0 });
        const auto& [x, y, z, w] = pose.orientation;
        REQUIRE(x == 0.0);
        REQUIRE(y == 0.0);
        REQUIRE(std::abs(z + w) < 1e-12);
        REQUIRE(std::abs(w * w - 0.5) < 1e-12);
    }
    SECTION("half turns yield unit quaternions even with calibration roundoff")
    {
        const std::array rotations{ "[[1.00001, 0, 0], [0, -1, 0], [0, 0, -1]]", "[[-1, 0, 0], [0, 1, 0], [0, 0, -1]]",
                                    "[[-1, 0, 0], [0, -1, 0], [0, 0, 1]]" };
        for (std::size_t axis = 0; axis < rotations.size(); ++axis)
        {
            CAPTURE(axis);
            auto current = group;
            const auto rotated = right_with_rotation(rotations[axis]);
            REQUIRE(parse_stereo_calibration(reference + cameras + left + rotated, current).empty());
            const auto& q = current.streams[1].pose.value().orientation;
            for (std::size_t i = 0; i < q.size(); ++i)
                REQUIRE(std::abs(std::abs(q[i]) - (i == axis ? 1.0 : 0.0)) < 1e-12);
        }
    }
    SECTION("a reflection or shear invalidates only the right pose")
    {
        for (const auto* rotation : { "[[-1, 0, 0], [0, 1, 0], [0, 0, 1]]", "[[1, 0.01, 0], [0, 1, 0], [0, 0, 1]]" })
        {
            CAPTURE(rotation);
            auto current = group;
            const auto warnings =
                parse_stereo_calibration(reference + cameras + left + right_with_rotation(rotation), current);
            REQUIRE(warnings.size() == 1);
            REQUIRE_THAT(warnings.front(), ContainsSubstring("invalid device pose"));
            REQUIRE_FALSE(current.streams[1].pose);
            REQUIRE(current.streams[0].intrinsics);
            REQUIRE(current.streams[1].intrinsics);
        }
    }
    SECTION("a duplicate left eye leaves the unique right lens and baseline usable")
    {
        const auto warnings = parse_stereo_calibration(reference + cameras + left + right + left, group);
        REQUIRE(warnings.size() == 1);
        REQUIRE_THAT(warnings.front(), ContainsSubstring("duplicate") && ContainsSubstring("cam_0"));
        REQUIRE_FALSE(group.streams[0].intrinsics);
        REQUIRE(group.streams[1].intrinsics);
        REQUIRE(group.streams[1].pose.value().position[0] == 0.12);
    }
    SECTION("conflicting right eyes supply neither lens nor baseline in either order")
    {
        auto other = right;
        other.replace(other.find("-120"), 4, "-220");
        for (const auto& entries : { right + other, other + right })
        {
            auto current = group;
            const auto warnings = parse_stereo_calibration(reference + cameras + left + entries, current);
            REQUIRE(warnings.size() == 1);
            REQUIRE_THAT(warnings.front(), ContainsSubstring("duplicate") && ContainsSubstring("cam_1"));
            REQUIRE(current.streams[0].intrinsics);
            REQUIRE_FALSE(current.streams[1].intrinsics);
            REQUIRE_FALSE(current.streams[1].pose);
        }
    }
    SECTION("repeated entries for both eyes leave the SDK lens intact")
    {
        group.streams[1].intrinsics = Intrinsics{ 510, 511, 807, 598, DistortionModel::FISHEYE, { 0, 0, 0, 0 } };
        const auto warnings = parse_stereo_calibration(reference + cameras + left + left + right + right + right, group);
        REQUIRE(warnings.size() == 2);
        REQUIRE_FALSE(group.streams[0].intrinsics);
        REQUIRE(group.streams[1].intrinsics.value().fx == 510);
        REQUIRE_FALSE(group.streams[1].pose);
    }
    SECTION("a missing coefficient only invalidates its own eye in either order")
    {
        auto incomplete = left;
        incomplete.replace(incomplete.find("k4"), 2, "k5");
        for (const auto& entries : { incomplete + right, right + incomplete })
        {
            auto current = group;
            const auto warnings = parse_stereo_calibration(reference + cameras + entries, current);
            REQUIRE(warnings.size() == 1);
            REQUIRE_THAT(warnings.front(), ContainsSubstring("head/left") && ContainsSubstring("k4"));
            REQUIRE_FALSE(current.streams[0].intrinsics);
            REQUIRE(current.streams[1].intrinsics);
            REQUIRE(current.streams[1].pose);
            REQUIRE(current.streams[1].pose->position[0] == 0.12);
        }
    }
    SECTION("the library's rejection reason survives and the right pose is independent")
    {
        auto invalid = right;
        invalid.replace(invalid.find("fx: 500"), 7, "fx: 0");
        const auto warnings = parse_stereo_calibration(reference + cameras + left + invalid, group);
        REQUIRE(warnings.size() == 1);
        REQUIRE_THAT(warnings.front(), ContainsSubstring("head/right") && ContainsSubstring(problem_with(Intrinsics{})));
        REQUIRE(group.streams[0].intrinsics);
        REQUIRE_FALSE(group.streams[1].intrinsics);
        REQUIRE(group.streams[1].pose);
    }
    SECTION("both lenses are usable without a reference camera")
    {
        const auto warnings = parse_stereo_calibration("calibration_info: {}\n" + cameras + left + right, group);
        REQUIRE(warnings.size() == 1);
        REQUIRE_THAT(warnings.front(), ContainsSubstring("reference_camera"));
        REQUIRE(group.streams[0].intrinsics);
        REQUIRE(group.streams[1].intrinsics);
        REQUIRE(group.streams[0].intrinsics->cy == 657.25);
        REQUIRE_FALSE(group.streams[1].pose);
    }
    SECTION("the 1600x1200 crop shifts only the vertical principal point of each eye")
    {
        group = settings_for(parse_camera_argument("head:height=1200", "orbbec_ego")).describe("head");
        REQUIRE(parse_stereo_calibration(reference + cameras + left + right, group).empty());
        for (const auto& stream : group.streams)
        {
            REQUIRE(stream.intrinsics);
            const auto& k = *stream.intrinsics;
            REQUIRE(k.fx == 500);
            REQUIRE(k.fy == 501);
            REQUIRE(k.cx == 803);
            REQUIRE(k.cy == 607.25);
            REQUIRE(k.distortion_model == DistortionModel::FISHEYE);
            REQUIRE(k.distortion == std::vector<double>{ 0.1, 0.2, 0.3, 0.4 });
        }
        REQUIRE(group.streams[1].pose);
        REQUIRE(group.streams[1].pose->position[0] == 0.12);
    }
    SECTION("the SDK lens is already in output pixels and flash fills only the other eye")
    {
        group = settings_for(parse_camera_argument("head:height=1200", "orbbec_ego")).describe("head");
        group.streams[1].intrinsics = Intrinsics{ 510, 511, 807, 598, DistortionModel::FISHEYE, { 0, 0, 0, 0 } };
        REQUIRE(parse_stereo_calibration(reference + cameras + left + right, group).empty());
        REQUIRE(group.streams[0].intrinsics.value().cy == 607.25);
        REQUIRE(group.streams[1].intrinsics.value().cy == 598);
        REQUIRE(group.streams[1].intrinsics->fx == 510);
        REQUIRE(group.streams[1].pose);
    }
    SECTION("a 1200-row output does not imply a crop for other calibration sizes")
    {
        group = settings_for(parse_camera_argument("head:height=1200", "orbbec_ego")).describe("head");
        auto native = left;
        native.replace(native.find("1300"), 4, "1200");
        auto unknown = right;
        unknown.replace(unknown.find("1300"), 4, "1400");
        const auto warnings = parse_stereo_calibration(reference + cameras + native + unknown, group);
        REQUIRE(warnings.size() == 1);
        REQUIRE(group.streams[0].intrinsics.value().cy == 657.25);
        REQUIRE_FALSE(group.streams[1].intrinsics);
        REQUIRE(group.streams[1].pose);
    }
    SECTION("an unknown image transform keeps the baseline alone")
    {
        group = settings_for(parse_camera_argument("head:height=1100", "orbbec_ego")).describe("head");
        const auto warnings = parse_stereo_calibration(reference + cameras + left + right, group);
        REQUIRE(warnings.size() == 2);
        REQUIRE_FALSE(group.streams[0].intrinsics);
        REQUIRE_FALSE(group.streams[1].intrinsics);
        REQUIRE(group.streams[1].pose);
    }
}

TEST_CASE("EGO reports the IMU pose in the left optical frame in metres", "[unit][camera_orbbec_ego]")
{
    // cam0.T_cam_imu from an EGO's OB_RAW_DATA_IMU_CALIB_YAML.
    const auto pose = parse_imu_calibration(R"(cam0:
  T_cam_imu:
    - [ 9.9998237884521535e-01, -3.2865352848861920e-03,  4.9437521059938492e-03, 48. ]
    - [ 3.3053305831179901e-03,  9.9998732310930805e-01, -3.7984747487181630e-03, 5. ]
    - [-4.9312056132983827e-03,  3.8147485502379656e-03,  9.9998056526349444e-01, -21.84 ]
    - [ 0., 0., 0., 1. ]
)");
    REQUIRE(pose);
    const auto& [x, y, z] = pose->position;
    REQUIRE(std::abs(x - 0.048) < 1e-12);
    REQUIRE(std::abs(y - 0.005) < 1e-12);
    REQUIRE(std::abs(z + 0.02184) < 1e-12);

    constexpr std::array expected{ 0.001903317656936, 0.002468754777126, 0.001647976711841, 0.999993783382929 };
    const auto& q = pose->orientation;
    const double sign = std::copysign(1.0, q[3]); // q and -q represent the same rotation.
    for (std::size_t i = 0; i < q.size(); ++i)
        REQUIRE(std::abs(sign * q[i] - expected[i]) < 1e-12);
}

TEST_CASE("EGO accepts compact IMU transforms and validates the homogeneous row", "[unit][camera_orbbec_ego]")
{
    const std::string compact = R"(cam0:
  T_cam_imu:
    - [1, 0, 0, 48]
    - [0, 1, 0, 5]
    - [0, 0, 1, -20]
)";
    const auto pose = parse_imu_calibration(compact);
    REQUIRE(pose);
    REQUIRE(pose->position == std::array{ 0.048, 0.005, -0.020 });

    for (const auto* row : { "[1, 0, 0, 1]", "[5e-7, 0, 0, 1]", "[0, 0, 0, 0]", "[0, 0, 0, 1.0000005]",
                             "[0, .nan, 0, 1]", "[0, 0, .inf, 1]", "[0, 0, 1]" })
    {
        CAPTURE(row);
        REQUIRE_FALSE(parse_imu_calibration(compact + "    - " + row));
    }
    REQUIRE_FALSE(parse_imu_calibration(compact + "    - [0, 0, 0, 1]\n    - [0, 0, 0, 1]"));
    REQUIRE_FALSE(parse_imu_calibration("cam0: {T_cam_imu: [[1,0,0,0], [0,1,0,0,0], [0,0,1,0]]}"));
}

TEST_CASE("EGO keeps serving when the requested serial is absent", "[integration][camera_orbbec_ego]")
{
    TemporaryDirectory directory;
    const auto endpoint = directory.socket_path();
    PluginProcess plugin(EGO_PLUGIN, { "--endpoint=" + endpoint, "--camera=missing:device=absent-test-camera" });
    const auto listed = listed_when_serving(endpoint);
    REQUIRE(listed.has_value());
    REQUIRE(listed->empty());
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("EGO refuses an unknown option at the plugin entry point", "[integration][camera_orbbec_ego]")
{
    TemporaryDirectory directory;
    PluginProcess plugin(EGO_PLUGIN, { "--endpoint=" + directory.socket_path(), "--camera=ego:widht=1600" });
    REQUIRE(plugin.wait(5s) == 1);
}

static void require_stereo_pair(const FrameSet& frames)
{
    REQUIRE(frames.image_count() == 2);
    const auto first = frames.image(0);
    const auto left = first.info.device_time_ns;
    const auto right = frames.image(1).info.device_time_ns;
    REQUIRE(left > 0);
    REQUIRE(right > 0);
    const double half_frame_ns = 0.5e9 / first.stream->frame_rate;
    REQUIRE(static_cast<double>(std::abs(right - left)) <= half_frame_ns);
}

static auto stereo_pixels(const FrameSet& frames)
{
    return std::array{ pixels_of(frames.image(0)), pixels_of(frames.image(1)) };
}

TEST_CASE("EGO publishes stereo frames and inertial samples across processes", "[device][camera_orbbec_ego]")
{
    if (ego_backend().discover().empty())
        SKIP("no EGO camera attached");
    TemporaryDirectory directory;
    const auto endpoint = directory.socket_path();
    PluginProcess plugin(EGO_PLUGIN, { "--endpoint=" + endpoint, "--camera=head:imu=400" });
    auto reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader);
    const auto& group = reader->group();
    REQUIRE(group.streams.size() == 2);
    for (const auto& stream : group.streams)
    {
        REQUIRE(stream.intrinsics);
        REQUIRE(stream.intrinsics->distortion_model == DistortionModel::FISHEYE);
        REQUIRE(stream.intrinsics->distortion.size() == 4);
        REQUIRE(stream.pose);
    }
    REQUIRE(group.streams[1].pose->position[0] > 0.02);
    REQUIRE(group.streams[1].pose->position[0] < 0.25);
    REQUIRE(group.imu);
    REQUIRE(group.imu->pose);
    const auto& [x, y, z] = group.imu->pose->position;
    const double imu_distance = std::hypot(x, y, z);
    REQUIRE(imu_distance > 0.01);
    REQUIRE(imu_distance < 0.10);
    auto held = reader->next(10s);
    REQUIRE(held);
    require_stereo_pair(*held);
    const auto pixels = stereo_pixels(*held);
    REQUIRE(is_a_picture(pixels[0]));
    REQUIRE(is_a_picture(pixels[1]));
    REQUIRE_FALSE(std::ranges::equal(pixels[0], pixels[1]));
    const auto generation = held->generation();
    std::array previous{ held->image(0).info, held->image(1).info };
    const auto check_next = [&](const FrameSet& frames)
    {
        require_stereo_pair(frames);
        REQUIRE(frames.generation() == generation);
        for (std::size_t eye = 0; eye < previous.size(); ++eye)
        {
            const auto current = frames.image(eye).info;
            REQUIRE(current.device_frame_id > previous[eye].device_frame_id);
            REQUIRE(current.device_time_ns > previous[eye].device_time_ns);
            previous[eye] = current;
        }
    };
    for (int i = 0; i < 30; ++i)
    {
        const auto frames = reader->next(5s);
        REQUIRE(frames);
        check_next(*frames);
        REQUIRE(frames->timeline().capture_ns == TIME_UNKNOWN);
        REQUIRE(frames->timeline().sdk_ready_ns > 0);
        REQUIRE(frames->timeline().sdk_ready_ns <= frames->timeline().published_ns);
    }
    REQUIRE(std::ranges::equal(stereo_pixels(*held), pixels));
    held.reset();
    require_inertial_samples(*reader);
    std::uint64_t samples = 0;
    for (int i = 0; i < 600; ++i)
    {
        const auto frames = reader->next(5s);
        REQUIRE(frames);
        check_next(*frames);
        REQUIRE(frames->imu().size() == frames->imu_count());
        samples += frames->imu_count();
    }
    REQUIRE(samples > 0);
    reader.reset();
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("EGO publishes both NV12 planes of each eye across processes on the GPU", "[device][gpu][camera_orbbec_ego]")
{
    if (!cuda_unavailable().empty())
        SKIP(cuda_unavailable());
    if (ego_backend().discover().empty())
        SKIP("no EGO camera attached");
    TemporaryDirectory directory;
    const auto endpoint = directory.socket_path();
    PluginProcess plugin(EGO_PLUGIN, { "--endpoint=" + endpoint, "--camera=head:memory=gpu,gpu=0,imu=400" });
    auto reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader);
    const auto read_pair = [](const FrameSet& frames)
    {
        require_stereo_pair(frames);
        std::array<std::vector<std::byte>, 2> eyes;
        for (std::size_t eye = 0; eye < eyes.size(); ++eye)
        {
            const auto image = frames.image(eye);
            REQUIRE(image.stream->on_gpu());
            REQUIRE(image.stream->pixel_format == PixelFormat::NV12);
            auto& bytes = eyes[eye];
            bytes = pixels_of(image);
            const auto luma_bytes = image.stream->width * image.stream->height;
            REQUIRE(bytes.size() == luma_bytes * 3 / 2);
            const auto uv = bytes.begin() + luma_bytes;
            // A grey scene can have a constant, neutral chroma plane.
            const auto nonzero = [](std::byte value) { return value != std::byte{}; };
            REQUIRE(std::any_of(bytes.begin(), uv, nonzero));
            REQUIRE(std::any_of(uv, bytes.end(), nonzero));
        }
        return eyes;
    };
    auto held = reader->next(10s);
    REQUIRE(held);
    const auto pixels = read_pair(*held);
    for (int i = 0; i < 30; ++i)
    {
        const auto frames = reader->next(5s);
        REQUIRE(frames);
        read_pair(*frames);
    }
    REQUIRE(std::ranges::equal(read_pair(*held), pixels));
    held.reset();
    require_inertial_samples(*reader);
    reader.reset();
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("EGO applies the selected serial, video profile and IMU rate", "[device][camera_orbbec_ego]")
{
    const auto cameras = ego_backend().discover();
    if (cameras.empty())
        SKIP("no EGO camera attached");
    const auto& serial = cameras.front().options.at("device");
    REQUIRE_FALSE(serial.empty());
    REQUIRE(cameras.front().id == "ego-" + serial);
    REQUIRE(cameras.front().calibration.empty());
    TemporaryDirectory directory;
    const auto endpoint = directory.socket_path();
    PluginProcess plugin(
        EGO_PLUGIN, { "--endpoint=" + endpoint, "--camera=head:device=" + serial + ",height=1200,imu=1000" });
    auto reader = open_when_ready(endpoint, "head");
    REQUIRE(reader);
    for (const auto& stream : reader->group().streams)
    {
        REQUIRE(stream.height == 1200);
        REQUIRE(stream.intrinsics);
        REQUIRE(stream.intrinsics->distortion_model == DistortionModel::FISHEYE);
        REQUIRE(stream.intrinsics->distortion.size() == 4);
    }
    REQUIRE(reader->group().imu);
    REQUIRE(reader->group().imu->rate == 1000);
    {
        const auto frames = reader->next(10s);
        REQUIRE(frames);
        require_stereo_pair(*frames);
    }
    require_inertial_samples(*reader);
    reader.reset();
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("EGO publishes file intrinsics for the selected image size", "[device][camera_orbbec_ego]")
{
    if (ego_backend().discover().empty())
        SKIP("no EGO camera attached");
    TemporaryDirectory directory;
    const auto endpoint = directory.socket_path();
    const auto path = endpoint + ".yaml";
    {
        std::ofstream file(path);
        file << "streams:\n"
                "  left:\n"
                "    width: 1600\n"
                "    height: 1200\n"
                "    intrinsics: {fx: 512.25, fy: 512, cx: 800, cy: 600}\n";
        REQUIRE(file.good());
    }
    PluginProcess plugin(
        EGO_PLUGIN, { "--endpoint=" + endpoint, "--camera=head:height=1200,imu=400,calibration=" + path });
    auto reader = open_when_ready(endpoint, "head");
    REQUIRE(reader);
    const auto& group = reader->group();
    REQUIRE(group.streams.size() == 2);
    REQUIRE(group.streams[0].height == 1200);
    REQUIRE(group.streams[0].intrinsics);
    REQUIRE(group.streams[0].intrinsics->fx == 512.25);
    REQUIRE(group.streams[1].intrinsics);
    REQUIRE(group.streams[1].intrinsics->distortion_model == DistortionModel::FISHEYE);
    REQUIRE(group.streams[1].pose);
    REQUIRE(group.imu);
    REQUIRE(group.imu->pose);
    require_inertial_samples(*reader);
    reader.reset();
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("EGO rejects controls outside the active profile before applying them", "[device][camera_orbbec_ego]")
{
    const auto backend = ego_backend();
    if (backend.discover().empty())
        SKIP("no EGO camera attached");
    const auto missing = parse_camera_argument("head:device=absent-test-camera", backend.name);
    for (const auto* option : { "gain=2147483647", "sharpness=2147483647" })
    {
        const auto argument = std::string("wrist:exposure=1000,") + option;
        const std::array config{ missing, parse_camera_argument(argument, backend.name) };
        REQUIRE_THROWS_MATCHES(backend.open(config), std::invalid_argument,
                               Catch::Matchers::MessageMatches(ContainsSubstring("camera 'wrist' (orbbec_ego backend)") &&
                                                               ContainsSubstring(option) && ContainsSubstring("range [") &&
                                                               ContainsSubstring("] step ")));
    }
}

TEST_CASE("EGO serves stereo after applying manual colour controls from YAML", "[device][camera_orbbec_ego]")
{
    if (ego_backend().discover().empty())
        SKIP("no EGO camera attached");
    TemporaryDirectory directory;
    const auto endpoint = directory.socket_path();
    const auto path = endpoint + ".yaml";
    {
        std::ofstream config(path);
        config << "cameras:\n"
                  "  head:\n"
                  "    backend: orbbec_ego\n"
                  "    auto_exposure: false\n"
                  "    exposure: 1000\n"
                  "    gain: 1200\n"
                  "    auto_white_balance: false\n"
                  "    white_balance: 4500\n"
                  "    brightness: 11\n"
                  "    contrast: 51\n"
                  "    saturation: 65\n"
                  "    sharpness: 25\n"
                  "    power_frequency: 1\n";
        REQUIRE(config.good());
    }
    PluginProcess plugin(EGO_PLUGIN, { "--endpoint=" + endpoint, "--config=" + path });
    auto reader = open_when_ready(endpoint, "head");
    REQUIRE(reader);
    auto frames = reader->next(10s);
    REQUIRE(frames);
    require_stereo_pair(*frames);
    frames.reset();
    reader.reset();
    REQUIRE(plugin.stop(SIGINT) == 0);
}

TEST_CASE("EGO releases and reopens the SDK device while the reader stays connected", "[device][camera_orbbec_ego]")
{
    const auto backend = ego_backend();
    if (backend.discover().empty())
        SKIP("no EGO camera attached");

    // Simulate only the loss notification. The host releases the real camera and reopens it on the same SDK context.
    struct LostOnPoll final : CameraSource
    {
        std::unique_ptr<CameraSource> source;
        GroupDescription describe() const override
        {
            return source->describe();
        }
        void start(FrameOutput& output) override
        {
            source->start(output);
        }
        void stop() override
        {
            source->stop();
        }
        bool lost() const override
        {
            return true;
        }
    };

    TemporaryDirectory directory;
    const auto endpoint = directory.socket_path();
    CameraHost host(endpoint);
    const std::array config{ parse_camera_argument(
        "head:exposure=1500,gain=1200,white_balance=4500,imu=400,"
        "brightness=9,contrast=49,saturation=63,sharpness=23,power_frequency=0",
        backend.name) };
    auto first = std::make_unique<LostOnPoll>();
    first->source = std::move(backend.open(config).front().source);
    REQUIRE(first->source);
    const auto device = first->describe();
    const auto& left = device.streams.at(0);
    REQUIRE(left.intrinsics);
    auto lens = *left.intrinsics;
    lens.fx += 1;
    const Calibration calibration{ { "left", { left.width, left.height, lens, {} } } };
    const auto check_calibration = [&](const GroupDescription& group)
    {
        REQUIRE(group.streams.at(0).intrinsics.value().fx == lens.fx);
        REQUIRE(group.streams.at(1).intrinsics.value().fx == device.streams.at(1).intrinsics.value().fx);
        REQUIRE(group.streams.at(1).pose.value().position == device.streams.at(1).pose.value().position);
        REQUIRE(group.imu.value().pose.value().position == device.imu.value().pose.value().position);
    };
    host.add_camera(std::move(first), DEFAULT_SLOT_COUNT, calibration);
    host.start();
    auto reader = CameraReader::open("head", { .window = 2, .order = DeliveryOrder::NEWEST }, { .endpoint = endpoint });
    check_calibration(reader.group());
    const auto before = reader.next(10s);
    REQUIRE(before);
    require_stereo_pair(*before);
    const auto pixels = stereo_pixels(*before);
    REQUIRE(host.release_lost() == std::vector<std::string>{ "head" });
    REQUIRE_FALSE(reader.next(100ms));
    auto reopened = backend.open(config);
    INFO(reopened.front().absent);
    REQUIRE(reopened.front().source);
    host.add_camera(std::move(reopened.front().source), DEFAULT_SLOT_COUNT, calibration);
    const auto after = reader.next(10s);
    REQUIRE(after);
    REQUIRE(after->generation() == before->generation() + 1);
    check_calibration(reader.group());
    const auto rejoined = CameraReader::open("head", {}, { .endpoint = endpoint });
    check_calibration(rejoined.group());
    require_stereo_pair(*after);
    REQUIRE(std::ranges::equal(stereo_pixels(*before), pixels));
}
