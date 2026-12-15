// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <umi_gripper/calibration.hpp>
#include <umi_gripper/serial_device.hpp>
#include <umi_gripper/umi_gripper_connection.hpp>

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <pty.h>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unistd.h>

namespace
{
using namespace plugins::umi;
using namespace std::chrono_literals;
using Catch::Approx;
using Catch::Matchers::ContainsSubstring;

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

constexpr auto kV10 = "a55a1010e110000008000100040000003442b54b";
constexpr auto kV12 = "a55a12100102030405060708e110000018000100040000003442f0000c00010000000000000000000000a1eb";
// Same encoder reading, 4329 ms instead of 4321 ms.
constexpr auto kNextV12 = "a55a12100102030405060708e910000018000100040000003442f0000c0001000000000000000000000059a3";
constexpr auto kMissingHealth = "a55a12100102030405060708e110000008000100040000003442c9d5";
constexpr auto kSerial = "0102030405060708";

TEST_CASE("UMI layouts preserve board ID and timestamp units at every read boundary", "[umi][unit]")
{
    struct Fixture
    {
        std::string_view hex;
        std::optional<uint8_t> health;
    };
    constexpr Fixture fixtures[] = {
        { kV10, std::nullopt },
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

    const auto missing = decoder.feed(bytes(kMissingHealth)).at(0);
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

TEST_CASE("UMI nanosecond ticks reset at the legacy millisecond wrap boundary", "[umi][unit]")
{
    Clock clock;
    constexpr int64_t legacy_wrap_ns = (1LL << 32) * 1'000'000;
    Frame frame{ 0x13, kSerial, legacy_wrap_ns - 4'000'000, 0, 0 };
    REQUIRE(clock.observe(frame) == frame.raw_ns);
    frame.raw_ns = 4'000'000;
    CHECK(clock.observe(frame) == frame.raw_ns);
    CHECK(clock.resets == 1);
}

struct CalibrationFile
{
    std::filesystem::path path;

    CalibrationFile()
    {
        auto dir = (std::filesystem::temp_directory_path() / "umi-calibration-XXXXXX").string();
        REQUIRE(mkdtemp(dir.data()) != nullptr);
        path = std::filesystem::path(dir) / "gripper.yaml";
    }

    ~CalibrationFile()
    {
        std::error_code ec;
        std::filesystem::remove_all(path.parent_path(), ec);
    }
};

TEST_CASE("UMI calibration validates both measured and loaded parameters", "[umi][unit]")
{
    static_assert(!std::is_aggregate_v<Calibration>);
    static_assert(!std::is_default_constructible_v<Calibration>);
    CHECK_THROWS_AS(Calibration::measure("", 0, 90, 26), std::invalid_argument);
    CHECK_THROWS_AS(Calibration::measure(kSerial, 361, 451, 26), std::invalid_argument);
    CHECK_THROWS_AS(Calibration::measure(kSerial, 0, 90, 0), std::invalid_argument);

    CalibrationFile file;
    const char* serial = kSerial;
    const char* zero = "0";
    const char* radius = "26";
    std::string expected;
    SECTION("non-hex serial")
    {
        serial = "010203040506070X";
        expected = "gripper_serial '010203040506070X'";
    }
    SECTION("non-finite zero angle")
    {
        zero = ".nan";
        expected = "distance_zero_angle '.nan'";
    }
    SECTION("malformed zero angle")
    {
        zero = "unknown";
        expected = "'distance_zero_angle' value 'unknown'";
    }
    SECTION("negative gear radius")
    {
        radius = "-1";
        expected = "gear_radius=-1";
    }
    SECTION("malformed gear radius")
    {
        radius = "26mm";
        expected = "'gear_radius' value '26mm'";
    }
    std::ofstream(file.path) << "gripper_serial: '" << serial << "'\ndistance_zero_angle: " << zero
                             << "\ndirections: '+'\ngear_radius: " << radius << '\n';
    CHECK_THROWS_WITH(Calibration::load(file.path), ContainsSubstring(expected));
}

TEST_CASE("UMI calibration rejects invalid directions before reading other fields", "[umi][unit]")
{
    CalibrationFile file;
    for (const std::string sign : { "?", "+1", "" })
    {
        std::ofstream(file.path) << "directions: '" << sign << "'\n";
        CHECK_THROWS_WITH(
            Calibration::load(file.path), "Invalid calibration 'directions' value '" + sign + "'; expected '+' or '-'");
    }
    for (const auto* yaml : { "{}", "directions: null", "directions: ['+']" })
    {
        std::ofstream(file.path) << yaml << '\n';
        CHECK_THROWS_WITH(Calibration::load(file.path), "Calibration field 'directions' must be '+' or '-'");
    }
}

TEST_CASE("UMI calibration preserves both YAML directions across a round trip", "[umi][unit]")
{
    for (const char sign : { '+', '-' })
    {
        CAPTURE(sign);
        CalibrationFile file;
        std::ofstream(file.path) << "gripper_serial: '" << kSerial << "'\ndistance_zero_angle: 0\ndirections: '" << sign
                                 << "'\ngear_radius: 26\n";
        const auto loaded = Calibration::load(file.path);
        const double open = sign == '+' ? 90.0 : -90.0;
        CHECK(loaded.opening_m(open).value() == Approx(0.081681409));
        CHECK_FALSE(loaded.opening_m(-open));

        std::filesystem::remove(file.path);
        loaded.save(file.path);
        CHECK(Calibration::load(file.path).opening_m(open) == loaded.opening_m(open));
    }
}

TEST_CASE("UMI calibration measures full separation in metres in either direction", "[umi][unit]")
{
    const auto cal = Calibration::measure(kSerial, 5, 275, 26);
    CHECK(cal.opening_m(5) == 0.0);
    CHECK(cal.opening_m(5.1) == 0.0);
    CHECK_FALSE(cal.opening_m(10));
    CHECK_FALSE(cal.opening_m(std::numeric_limits<double>::quiet_NaN()));
    CHECK(cal.opening_m(275).value() == Approx(0.081681409));
    CHECK(Calibration::measure(kSerial, 355, 85, 26).opening_m(85).value() == Approx(0.081681409));
    CHECK_THROWS(Calibration::measure(kSerial, 0, 0, 26));

    CalibrationFile file;
    const auto& path = file.path;
    cal.save(path);
    // A second operator could have started calibration before the first save.
    const auto other = Calibration::measure(kSerial, 355, 85, 26);
    CHECK_THROWS_AS(other.save(path), std::system_error);
    const auto loaded = Calibration::load(path);
    std::filesystem::remove(path);
    CHECK(loaded.serial() == kSerial);
    CHECK(loaded.opening_m(275) == cal.opening_m(275));
    CHECK_THROWS(Calibration::load(path));
}

// A pseudo-terminal and a temporary USB tree exercise discovery and the serial reader together.
struct TestGripper
{
    int master = -1;
    std::filesystem::path root;
    DiscoveryPaths paths;
    int64_t now_ns = 0;

    TestGripper()
    {
        auto dir = (std::filesystem::temp_directory_path() / "umi-XXXXXX").string();
        REQUIRE(mkdtemp(dir.data()) != nullptr);
        root = dir;
        paths = { root / "dev", root / "sys/dev/char" };
        std::filesystem::create_directory(paths.dev_dir);
    }

    ~TestGripper()
    {
        unplug();
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }

    Device descriptor() const
    {
        return discover("", kSerial, paths).value();
    }

    std::filesystem::path add_port(const char* name, const char* target, const char* serial)
    {
        std::filesystem::create_symlink(target, paths.dev_dir / name);
        struct stat info
        {
        };
        REQUIRE(stat(target, &info) == 0);
        const auto id = std::to_string(major(info.st_rdev)) + ":" + std::to_string(minor(info.st_rdev));
        const auto board = paths.sys_dev_char_dir / id;
        std::filesystem::create_directories(board / "device");
        std::ofstream(board / "device/bInterfaceNumber") << "03";
        std::ofstream(board / "idVendor") << "2e8a";
        std::ofstream(board / "idProduct") << "000a";
        std::ofstream(board / "serial") << serial;
        return board;
    }

    std::filesystem::path plug_in()
    {
        int slave;
        char path[128];
        REQUIRE(openpty(&master, &slave, path, nullptr, nullptr) == 0);
        close(slave);
        return add_port("ttyACM0", path, kSerial);
    }

    void unplug()
    {
        if (master >= 0)
            close(master);
        master = -1;
        std::error_code ec;
        std::filesystem::remove(paths.dev_dir / "ttyACM0", ec);
    }

    void send(std::string_view packet)
    {
        const auto data = bytes(packet);
        REQUIRE(write(master, data.data(), data.size()) == static_cast<ssize_t>(data.size()));
    }

    UmiGripperConnection connection(const Calibration& calibration = Calibration::measure(kSerial, 0, 90, 26))
    {
        return UmiGripperConnection(
            calibration, "", [this] { return now_ns; }, paths);
    }
};

TEST_CASE("UMI discovery selects only the gripper data interface", "[umi][unit]")
{
    TestGripper gripper;
    const auto& paths = gripper.paths;
    CHECK_FALSE(discover("", "", paths));
    const auto board = gripper.plug_in();
    const auto port = paths.dev_dir / "ttyACM0";
    const auto found = discover("", "", paths);
    REQUIRE(found);
    CHECK(found->path == port);
    CHECK(found->serial == kSerial);

    std::string expected;
    SECTION("debug console with the same serial")
    {
        std::ofstream(board / "device/bInterfaceNumber") << "01";
        expected = "USB interface 01 is not the UMI data interface (03)";
    }
    SECTION("unrelated vendor")
    {
        std::ofstream(board / "idVendor") << "ffff";
        expected = "USB ID ffff:000a does not match UMI (2e8a:000a)";
    }
    SECTION("unrelated product")
    {
        std::ofstream(board / "idProduct") << "ffff";
        expected = "USB ID 2e8a:ffff does not match UMI (2e8a:000a)";
    }
    SECTION("missing serial")
    {
        std::filesystem::remove(board / "serial");
        expected = "cannot read USB serial";
    }
    SECTION("missing sysfs interface")
    {
        std::filesystem::remove_all(board / "device");
        expected = "cannot resolve USB interface in sysfs";
    }
    SECTION("regular file")
    {
        gripper.unplug();
        std::ofstream(port) << "not a device";
        expected = "not a character device";
    }
    CHECK_FALSE(discover("", "", paths));
    UmiGripperConnection connection(
        Calibration::measure(kSerial, 0, 90, 26), port, [] { return 0; }, paths);
    CHECK(connection.poll().empty());
    CHECK(connection.status().state == core::PluginDeviceState_FAILED);
    CHECK(connection.status().reason == core::PluginDeviceReason_DEVICE_ERROR);
    CHECK_THAT(connection.status().error, ContainsSubstring(port.string() + ": " + expected));
    CHECK(connection.retry_delay() == 250ms);
}

TEST_CASE("UMI reports a missing explicit port and recovers when it appears", "[umi][unit]")
{
    TestGripper gripper;
    const auto port = gripper.paths.dev_dir / "ttyACM0";
    UmiGripperConnection connection(
        Calibration::measure(kSerial, 0, 90, 26), port, [&gripper] { return gripper.now_ns; }, gripper.paths);
    CHECK(connection.poll().empty());
    CHECK(connection.status().state == core::PluginDeviceState_DISCONNECTED);
    CHECK(connection.status().reason == core::PluginDeviceReason_NO_HARDWARE_SIGNAL);
    CHECK_THAT(connection.status().error, ContainsSubstring(port.string() + ": cannot inspect UMI port"));
    CHECK(connection.retry_delay() == 250ms);

    gripper.plug_in();
    gripper.now_ns += 250'000'000;
    CHECK(connection.poll().empty());
    CHECK(connection.status().error.empty());
    gripper.send(kV12);
    REQUIRE(connection.poll().size() == 1);
    CHECK(connection.status().state == core::PluginDeviceState_CONNECTED);
}

TEST_CASE("UMI discovery disambiguates grippers by serial or explicit port", "[umi][unit]")
{
    TestGripper gripper;
    const auto& paths = gripper.paths;
    gripper.plug_in();
    // A second character device supplies a distinct major/minor pair without opening another port.
    constexpr auto other = "0002030405060708";
    gripper.add_port("ttyACM1", "/dev/null", other);
    const auto port = paths.dev_dir / "ttyACM1";
    CHECK_THROWS_AS(discover("", "", paths), std::invalid_argument);
    CHECK_FALSE(discover("", "missing", paths));
    CHECK(discover("", kSerial, paths).value().path == paths.dev_dir / "ttyACM0");
    CHECK(discover("", other, paths).value().path == port);
    CHECK(discover(port, "", paths).value().serial == other);
    CHECK_THROWS_WITH(discover(port, kSerial, paths),
                      port.string() + ": USB serial " + other + " does not match requested " + kSerial);

    auto connection = gripper.connection();
    CHECK(connection.poll().empty());
    gripper.send(kV12);
    REQUIRE(connection.poll().size() == 1);
}

TEST_CASE("UMI discovery scans only ttyACM ports but accepts explicit aliases", "[umi][unit]")
{
    TestGripper gripper;
    const auto& paths = gripper.paths;
    gripper.plug_in();
    const auto alias = paths.dev_dir / "gripper";
    std::filesystem::rename(paths.dev_dir / "ttyACM0", alias);
    CHECK_FALSE(discover("", "", paths));
    CHECK(discover(alias, kSerial, paths).value().serial == kSerial);

    UmiGripperConnection connection(
        Calibration::measure(kSerial, 0, 90, 26), alias, [] { return 0; }, paths);
    CHECK(connection.poll().empty());
    gripper.send(kV12);
    REQUIRE(connection.poll().size() == 1);
}

TEST_CASE("UMI serial reader releases its port on shutdown and detects unplug", "[umi][unit]")
{
    TestGripper gripper;
    gripper.plug_in();
    const auto device = gripper.descriptor();
    {
        Reader reader(device);
        CHECK_THROWS_WITH(Reader{ device }, ContainsSubstring(device.path + ": lock UMI data port"));
        gripper.send(kV12);
        REQUIRE(reader.read_frames().at(0).angle_deg == 45);
        CHECK(reader.read_frames().empty());
    }
    Reader reopened(device);
    gripper.unplug();
    CHECK_THROWS_AS(reopened.read_frames(), std::system_error);
    CHECK_THROWS_WITH(Reader{ device }, ContainsSubstring(device.path + ": open UMI data port"));
}

TEST_CASE("UMI serial reader checks board identity before returning frames", "[umi][unit]")
{
    TestGripper gripper;
    gripper.plug_in();
    auto other = gripper.descriptor();
    other.serial = "0002030405060708";
    CHECK_THROWS_AS(Reader{ other }, std::system_error);

    Reader reader(gripper.descriptor());
    gripper.send(kV10);
    CHECK(reader.read_frames().at(0).board.empty());
    gripper.send(kV12);
    CHECK(reader.read_frames().at(0).board == kSerial);

    // A CRC-valid packet from another board after a matching packet in the same write.
    constexpr auto foreign = "a55a12100002030405060708e110000018000100040000003442f0000c000100000000000000000000003a0f";
    gripper.send(std::string(kV12) + foreign);
    CHECK_THROWS_WITH(reader.read_frames(),
                      other.path + ": UMI packet board " + other.serial + " does not match USB serial " + kSerial);
}

TEST_CASE("UMI retries missing and busy devices, then reads without restarting", "[umi][unit]")
{
    TestGripper device;
    auto connection = device.connection();
    const auto& status = connection.status();
    CHECK(connection.poll().empty());
    CHECK(status.path == "/gripper");
    CHECK(status.state == core::PluginDeviceState_DISCONNECTED);
    CHECK(status.reason == core::PluginDeviceReason_NO_HARDWARE_SIGNAL);
    CHECK(connection.retry_delay() == 250ms);

    device.plug_in();
    device.now_ns = 249'999'999;
    CHECK(connection.poll().empty());
    CHECK(status.state == core::PluginDeviceState_DISCONNECTED);
    CHECK(connection.retry_delay() == 1ns);
    {
        Reader busy(device.descriptor());
        ++device.now_ns;
        CHECK(connection.poll().empty());
        CHECK(status.state == core::PluginDeviceState_FAILED);
        CHECK(status.reason == core::PluginDeviceReason_DEVICE_ERROR);
        CHECK_THAT(status.error, ContainsSubstring((device.paths.dev_dir / "ttyACM0").string()));
        CHECK(connection.retry_delay() == 250ms);
    }
    device.now_ns = 500'000'000;
    CHECK(connection.poll().empty());
    CHECK(status.state == core::PluginDeviceState_DEGRADED);
    CHECK(status.reason == core::PluginDeviceReason_NO_CURRENT_DATA);
    CHECK(status.error.empty());
    CHECK(connection.retry_delay() == 0ns);
    device.send(kV12);
    const auto samples = connection.poll();
    REQUIRE(samples.size() == 1);
    CHECK(samples.front().opening_m.value() == Approx(0.0408407045));
    CHECK(samples.front().device_ns == 4'321'000'000);
    CHECK(samples.front().local_ns == device.now_ns);
    CHECK(status.state == core::PluginDeviceState_CONNECTED);
    CHECK(status.reason == core::PluginDeviceReason_NONE);
}

TEST_CASE("UMI closes a silent port and retries without inventing an initial sample", "[umi][unit]")
{
    TestGripper device;
    device.plug_in();
    auto connection = device.connection();
    CHECK(connection.poll().empty());
    device.now_ns = 250'000'000;
    CHECK(connection.poll().empty());
    CHECK(connection.status().state == core::PluginDeviceState_DEGRADED);
    CHECK(connection.status().reason == core::PluginDeviceReason_NO_CURRENT_DATA);
    CHECK(connection.retry_delay() == 250ms);
    device.now_ns += 250'000'000;
    CHECK(connection.poll().empty());
    CHECK(connection.retry_delay() == 0ns);
    device.send(kV12);
    REQUIRE(connection.poll().size() == 1);
    CHECK(connection.status().state == core::PluginDeviceState_CONNECTED);
}

TEST_CASE("UMI invalidates a cached reading once on timeout or unplug and recovers", "[umi][unit]")
{
    TestGripper device;
    device.plug_in();
    auto connection = device.connection();
    CHECK(connection.poll().empty());
    device.now_ns = 100'000'000;
    device.send(kV12);
    REQUIRE(connection.poll().size() == 1);

    SECTION("duplicates do not refresh the deadline")
    {
        device.now_ns = 349'999'999;
        device.send(kV12);
        CHECK(connection.poll().empty());
        CHECK(connection.stats().duplicates == 1);
        CHECK(connection.status().state == core::PluginDeviceState_CONNECTED);
        ++device.now_ns;
    }
    SECTION("unplug before the deadline")
    {
        device.unplug();
    }

    const auto invalid = connection.poll();
    REQUIRE(invalid.size() == 1);
    CHECK_FALSE(invalid.front().opening_m);
    CHECK(invalid.front().local_ns == device.now_ns);
    if (device.master < 0)
    {
        CHECK(connection.status().state == core::PluginDeviceState_DISCONNECTED);
        CHECK(connection.status().reason == core::PluginDeviceReason_NO_HARDWARE_SIGNAL);
        CHECK_THAT(connection.status().error, ContainsSubstring((device.paths.dev_dir / "ttyACM0").string()));
        device.plug_in();
    }
    else
    {
        CHECK(connection.status().state == core::PluginDeviceState_DEGRADED);
        CHECK(connection.status().reason == core::PluginDeviceReason_NO_CURRENT_DATA);
    }
    CHECK(connection.poll().empty());
    CHECK(connection.retry_delay() == 250ms);
    device.now_ns += 250'000'000;
    CHECK(connection.poll().empty());
    device.send(kNextV12);
    const auto recovered = connection.poll();
    REQUIRE(recovered.size() == 1);
    CHECK(recovered.front().opening_m.has_value());
    CHECK(connection.status().state == core::PluginDeviceState_CONNECTED);
    CHECK(connection.stats().samples == 2);
}

TEST_CASE("UMI reports encoder errors and recovers on the next healthy frame", "[umi][unit]")
{
    TestGripper device;
    device.plug_in();
    auto connection = device.connection();
    CHECK(connection.poll().empty());
    device.send(kMissingHealth);
    const auto invalid = connection.poll();
    REQUIRE(invalid.size() == 1);
    CHECK_FALSE(invalid.front().opening_m);
    CHECK(connection.status().state == core::PluginDeviceState_DEGRADED);
    CHECK(connection.status().reason == core::PluginDeviceReason_DEVICE_ERROR);
    // Recovery must use the existing open port even if it is no longer discoverable.
    std::filesystem::remove(device.paths.dev_dir / "ttyACM0");
    device.send(kNextV12);
    const auto recovered = connection.poll();
    REQUIRE(recovered.size() == 1);
    CHECK(recovered.front().opening_m.has_value());
    CHECK(connection.status().state == core::PluginDeviceState_CONNECTED);
    CHECK(connection.status().error.empty());
}

TEST_CASE("UMI distinguishes out-of-travel readings from encoder faults", "[umi][unit]")
{
    TestGripper device;
    device.plug_in();
    auto connection = device.connection(Calibration::measure(kSerial, 60, 90, 26));
    CHECK(connection.poll().empty());
    device.send(kV12);
    const auto samples = connection.poll();
    REQUIRE(samples.size() == 1);
    CHECK_FALSE(samples.front().opening_m);
    CHECK(connection.status().state == core::PluginDeviceState_DEGRADED);
    CHECK(connection.status().reason == core::PluginDeviceReason_CALIBRATION_FAILED);
}
} // namespace
