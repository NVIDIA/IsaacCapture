// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <umi_gripper/calibration.hpp>
#include <umi_gripper/serial.hpp>

#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <pty.h>
#include <string_view>
#include <unistd.h>

namespace
{
using namespace plugins::umi;
using Catch::Approx;

// Independently encoded LE fixtures with CRC-16/XMODEM, angle 45 degrees.
std::vector<uint8_t> bytes(std::string_view hex)
{
    std::vector<uint8_t> data(hex.size() / 2);
    for (auto& byte : data)
    {
        const auto result = std::from_chars(hex.data(), hex.data() + 2, byte, 16);
        REQUIRE(result.ptr == hex.data() + 2);
        hex.remove_prefix(2);
    }
    return data;
}

constexpr auto kV12 = "a55a12100102030405060708e110000018000100040000003442f0000c00010000000000000000000000a1eb";
constexpr auto kSerial = "0102030405060708";

TEST_CASE("UMI layouts preserve board ID and timestamp units at every read boundary", "[umi][unit]")
{
    struct Fixture
    {
        std::string_view hex;
        std::optional<uint8_t> health;
    };
    constexpr Fixture fixtures[] = {
        { "a55a1010e110000008000100040000003442b54b", std::nullopt },
        { "a55a11100102030405060708e110000008000100040000003442cc8c", std::nullopt },
        { kV12, 0 },
        { "a55a13100102030405060708040000000100000018000100040000003442f0000c00010000000000000000000000e66f", 0 },
    };
    for (const auto& [hex, health] : fixtures)
    {
        const auto packet = bytes(hex);
        const auto input = std::span(packet);
        for (size_t split = 0; split < packet.size(); ++split)
        {
            Decoder decoder;
            REQUIRE(decoder.feed(input.first(split)).empty());
            auto decoded = decoder.feed(input.subspan(split));
            REQUIRE(decoded.size() == 1);
            const auto& frame = decoded.front();
            CHECK(frame.version == packet[2]);
            CHECK(frame.board == (packet[2] == 0x10 ? "" : kSerial));
            CHECK(frame.raw_ns == (packet[2] == 0x13 ? 4294967300LL : 4321000000LL));
            CHECK(frame.health == health);
            CHECK(frame.angle_deg == 45.0);
        }
    }
}

TEST_CASE("UMI resynchronizes after corrupt and unsupported input within one read", "[umi][unit]")
{
    const auto good = bytes(kV12);
    auto bad_crc = good;
    bad_crc.back() ^= 1;
    for (const auto& bad :
         { bad_crc, bytes("a55aff10"), bytes("a55a101000000000ffff"),
           bytes("a55a12100102030405060708e110000018000100fa0000003442f0000c00010000000000000000000000d771"),
           bytes("a55a12100102030405060708e110000018000101040000003442f0000c00010000000000000000000000aa8e"),
           bytes("a55a12100102030405060708e11000001800010004000000c07ff0000c00010000000000000000000000dff6"),
           bytes("a55a12200102030405060708e110000018000100040000003442f0000c000100000000000000000000008734") })
    {
        Decoder decoder;
        auto batch = bad;
        batch.insert(batch.end(), good.begin(), good.end());
        batch.insert(batch.end(), good.begin(), good.end());
        CHECK(decoder.feed(batch).size() == 2);
        CHECK(decoder.rejected == 1);
    }
}

TEST_CASE("UMI distinguishes missing encoder health from a healthy reading on each frame", "[umi][unit]")
{
    Decoder decoder;
    const auto healthy = decoder.feed(bytes(kV12)).at(0);
    CHECK(healthy.health == 0);
    CHECK(healthy.encoder_healthy());
    CHECK(healthy.can_stream_angle());

    const auto missing = decoder.feed(bytes("a55a12100102030405060708e110000008000100040000003442c9d5")).at(0);
    CHECK_FALSE(missing.health.has_value());
    CHECK_FALSE(missing.encoder_healthy());
    CHECK_FALSE(missing.can_stream_angle());

    const auto degraded =
        decoder.feed(bytes("a55a12100102030405060708e110000018000100040000003442f0000c00010100000000000000000000e833"))
            .at(0);
    CHECK_FALSE(degraded.encoder_healthy());
    CHECK(degraded.can_stream_angle());
    CHECK(decoder.rejected == 0);
}

TEST_CASE("UMI rejects duplicate health fields even when the first code is zero", "[umi][unit]")
{
    Decoder decoder;
    const auto duplicate = bytes(
        "a55a12100102030405060708e110000028000100040000003442"
        "f0000c00010000000000000000000000f0000c00010000000000000000000000664d");
    CHECK(decoder.feed(duplicate).empty());
    CHECK(decoder.rejected == 1);
}

TEST_CASE("UMI exposes both fault and unknown sensor health codes", "[umi][unit]")
{
    Decoder decoder;
    CHECK(
        decoder.feed(bytes("a55a12100102030405060708e110000018000100040000003442f0000c00010200000000000000000000124b"))
            .at(0)
            .health == 2);
    CHECK(
        decoder.feed(bytes("a55a12100102030405060708e110000018000100040000003442f0000c0001ff00000000000000000000aa52"))
            .at(0)
            .health == 255);
}

TEST_CASE("UMI distinguishes duplicates, wraps, gaps and reboots", "[umi][unit]")
{
    Clock clock;
    constexpr int64_t wrap = (1LL << 32) * 1000000;
    Frame frame{ 0x12, kSerial, wrap - 4000000, 0, 0 };
    CHECK(clock.observe(frame) == wrap - 4000000);
    CHECK_FALSE(clock.observe(frame));
    CHECK(clock.duplicates == 1);
    frame.raw_ns = 4000000;
    CHECK(clock.observe(frame) == wrap + 4000000);
    frame.raw_ns = 30000000;
    CHECK(clock.observe(frame) == wrap + 30000000);
    CHECK(clock.gaps == 1);
    frame.raw_ns = 0;
    CHECK(clock.observe(frame) == 0);
    CHECK(clock.resets == 1);
}

TEST_CASE("UMI calibration measures full separation in metres in either direction", "[umi][unit]")
{
    const auto cal = Calibration::measure(kSerial, 5, 275, 26);
    REQUIRE(cal.direction == -1);
    CHECK(cal.opening_m(5) == 0.0);
    CHECK(cal.opening_m(5.1) == 0.0);
    CHECK_FALSE(cal.opening_m(10));
    CHECK_FALSE(cal.opening_m(std::numeric_limits<double>::quiet_NaN()));
    CHECK(cal.opening_m(275).value() == Approx(0.081681409));
    CHECK(Calibration::measure(kSerial, 355, 85, 26).opening_m(85).value() == Approx(0.081681409));
    CHECK_THROWS(Calibration::measure(kSerial, 0, 0, 26));
    CHECK_THROWS(Calibration::measure(kSerial, 0, 90, 0));
    CHECK_THROWS(Calibration::measure("", 0, 90, 26));

    const auto path = std::filesystem::temp_directory_path() / ("umi-" + std::to_string(getpid()) + ".yaml");
    cal.save(path);
    // A second operator could have started calibration before the first save.
    const auto other = Calibration::measure(kSerial, 355, 85, 26);
    CHECK_THROWS_AS(other.save(path), std::system_error);
    const auto loaded = Calibration::load(path);
    std::filesystem::remove(path);
    CHECK(loaded.serial == kSerial);
    CHECK(loaded.opening_m(275) == cal.opening_m(275));
    CHECK_THROWS(Calibration::load(path));
}

TEST_CASE("UMI serial reader releases its port on shutdown and detects unplug", "[umi][unit]")
{
    int master, slave;
    char path[128];
    REQUIRE(openpty(&master, &slave, path, nullptr, nullptr) == 0);
    close(slave);
    const Device device{ path, "" };
    {
        Reader reader(device);
        CHECK_THROWS_AS(Reader{ device }, std::system_error);
        const auto packet = bytes(kV12);
        REQUIRE(write(master, packet.data(), packet.size()) == static_cast<ssize_t>(packet.size()));
        REQUIRE(reader.read_frames().at(0).angle_deg == 45);
        CHECK(reader.read_frames().empty());
    }
    Reader reopened(device);
    close(master);
    CHECK_THROWS_AS(reopened.read_frames(), std::system_error);
}
} // namespace
