// SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <realhand_ffg_glove/realhand_ffg_glove_reader.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <future>
#include <initializer_list>
#include <stdexcept>
#include <termios.h>
#include <thread>
#include <unistd.h>

using namespace plugins::realhand_ffg_glove;
using namespace std::chrono_literals;

namespace
{
void check(bool condition, const char* message)
{
    INFO(message);
    REQUIRE(condition);
}

class FakeGlove
{
public:
    explicit FakeGlove(HandSide side = HandSide::Left) : side_(side)
    {
        fd_ = ::posix_openpt(O_RDWR | O_NOCTTY | O_NONBLOCK);
        check(fd_ >= 0 && ::grantpt(fd_) == 0 && ::unlockpt(fd_) == 0, "create PTY");
        port = ::ptsname(fd_);
    }
    ~FakeGlove()
    {
        ::close(fd_);
    }
    void reply()
    {
        uint8_t bytes[1024];
        ssize_t size;
        while ((size = ::read(fd_, bytes, sizeof(bytes))) > 0)
        {
            for (ssize_t i = 0; i < size; ++i)
            {
                if (auto frame = parser_.process(bytes[i]))
                {
                    if (frame->command == Command::Version)
                    {
                        ++version_queries;
                        if (respond)
                        {
                            send(Command::Version, { 0x88, 0x4E, 0, 0, static_cast<uint8_t>(side_ == HandSide::Right) });
                        }
                    }
                    else if (frame->command == Command::Position)
                    {
                        ++position_queries;
                        if (respond)
                        {
                            std::vector<uint8_t> payload(kNumSensors * sizeof(float));
                            for (std::size_t index = 0; index < kNumSensors; ++index)
                            {
                                float angle = static_cast<float>(index + 1);
                                std::memcpy(payload.data() + index * sizeof(float), &angle, sizeof(float));
                            }
                            send(Command::Position, payload);
                        }
                    }
                }
            }
        }
    }
    std::string port;
    bool respond = true;
    int version_queries = 0;
    int position_queries = 0;

private:
    void send(Command command, const std::vector<uint8_t>& payload)
    {
        const auto bytes = pack_frame(command, payload);
        check(::write(fd_, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size()), "PTY reply");
    }
    int fd_ = -1;
    HandSide side_;
    FrameParser parser_;
};

using FakeGloves = std::initializer_list<FakeGlove*>;

void tick(GloveReader& reader, FakeGloves gloves, GloveReader::Clock::time_point& now)
{
    reader.update(now);
    for (auto* glove : gloves)
    {
        glove->reply();
    }
    now += 2ms;
    std::this_thread::sleep_for(50us);
}

void pump(GloveReader& reader, FakeGloves gloves, std::chrono::milliseconds duration, GloveReader::Clock::time_point& now)
{
    const auto until = now + duration;
    while (now < until)
        tick(reader, gloves, now);
}

void pump_until(GloveReader& reader, FakeGloves gloves, GloveReader::Clock::time_point& now, const auto& ready)
{
    // The protocol clock is simulated, but scheduling the discovery worker takes real time.
    const auto deadline = GloveReader::Clock::now() + 2s;
    while (!ready() && GloveReader::Clock::now() < deadline)
        tick(reader, gloves, now);
    REQUIRE(ready());
}

bool test_port_in_use(const std::string&)
{
    // Exercise the real occupancy check separately from protocol timing.
    return false;
}

TEST_CASE("cold_start_and_silent_port", "[realhand_ffg_reader]")
{
    GloveReader::Clock::time_point now{ 1s };
    FakeGlove left;
    FakeGlove silent;
    silent.respond = false;
    GloveReader reader({ left.port, silent.port }, { 460800, 921600 }, test_port_in_use);
    const auto left_has_positions = [&] { return reader.endpoints()[0] && reader.endpoints()[0]->has_positions; };
    pump_until(reader, { &left, &silent }, now, left_has_positions);
    const auto queries_before = left.position_queries;
    pump(reader, { &left, &silent }, 650ms, now);
    check(left_has_positions(), "cold start discovers and queries left glove");
    check(!reader.endpoints()[1], "one glove never populates opposite side");
    check(left.position_queries - queries_before >= 25, "silent probes must not stall connected glove queries");
    check(reader.endpoints()[0]->positions[0] > 0, "live position data decoded");
    left.respond = false;
    pump(reader, { &left, &silent }, 1100ms, now);
    check(!reader.endpoints()[0], "stale glove disconnected");
    left.respond = true;
    pump_until(reader, { &left, &silent }, now, left_has_positions);
}

TEST_CASE("discovery_stops_with_two_gloves", "[realhand_ffg_reader]")
{
    GloveReader::Clock::time_point now{ 1s };
    FakeGlove left;
    FakeGlove right(HandSide::Right);
    FakeGlove unused;
    GloveReader reader({ left.port, right.port, unused.port }, { 460800 }, test_port_in_use);
    pump_until(reader, { &left, &right, &unused }, now, [&] { return reader.endpoints()[0] && reader.endpoints()[1]; });
    pump(reader, { &left, &right, &unused }, 2200ms, now);
    check(unused.version_queries == 0, "no extra serial ports probed after both gloves connect");
}

TEST_CASE("duplicate_side_is_skipped_until_the_active_glove_disconnects", "[realhand_ffg_reader]")
{
    GloveReader::Clock::time_point now{ 1s };
    FakeGlove primary;
    FakeGlove spare;
    GloveReader reader({ primary.port, spare.port }, { 460800 }, test_port_in_use);
    pump_until(reader, { &primary, &spare }, now, [&] { return spare.version_queries > 0; });
    pump(reader, { &primary, &spare }, 4300ms, now);
    REQUIRE(reader.endpoints()[0]);
    CHECK(reader.endpoints()[0]->serial->port() == primary.port);
    CHECK(spare.version_queries == 1);
    primary.respond = false;
    pump_until(reader, { &primary, &spare }, now,
               [&]
               {
                   const auto& endpoint = reader.endpoints()[0];
                   return endpoint && endpoint->serial->port() == spare.port && endpoint->has_positions;
               });
    REQUIRE(reader.endpoints()[0]);
    CHECK(reader.endpoints()[0]->serial->port() == spare.port);
    CHECK(reader.endpoints()[0]->has_positions);
    CHECK(spare.version_queries > 1);
}

TEST_CASE("duplicate_port_is_reprobed_when_its_device_changes", "[realhand_ffg_reader]")
{
    enum class Replacement
    {
        AfterDisconnect,
        BetweenScans,
        DuringProbe,
    };
    const auto replacement = GENERATE(Replacement::AfterDisconnect, Replacement::BetweenScans, Replacement::DuringProbe);
    CAPTURE(static_cast<int>(replacement));
    char path[] = "/tmp/ffg-duplicate-port.XXXXXX";
    REQUIRE(::mkdtemp(path) != nullptr);
    const struct TempDirectory
    {
        std::filesystem::path path;
        ~TempDirectory()
        {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } directory{ path };
    const auto port = directory.path / "ttyUSB1";
    GloveReader::Clock::time_point now{ 1s };
    FakeGlove left;
    FakeGlove duplicate;
    FakeGlove right(HandSide::Right);
    std::filesystem::create_symlink(duplicate.port, port);
    GloveReader reader({ left.port, port.string() }, { 460800 }, test_port_in_use);
    pump_until(reader, { &left, &duplicate }, now, [&] { return duplicate.version_queries > 0; });
    REQUIRE(reader.endpoints()[0]);
    REQUIRE_FALSE(reader.endpoints()[1]);
    if (replacement != Replacement::DuringProbe)
    {
        pump(reader, { &left, &duplicate }, 2200ms, now);
        REQUIRE(duplicate.version_queries == 1);
    }
    if (replacement == Replacement::AfterDisconnect)
    {
        std::filesystem::remove(port);
        pump(reader, { &left }, 2400ms, now);
    }
    const auto next_port = directory.path / "replacement";
    std::filesystem::create_symlink(right.port, next_port);
    std::filesystem::rename(next_port, port);

    const auto left_queries = left.position_queries;
    pump_until(
        reader, { &left, &right }, now, [&] { return reader.endpoints()[1] && reader.endpoints()[1]->has_positions; });
    CHECK(reader.endpoints()[1]->serial->port() == port.string());
    REQUIRE(reader.endpoints()[0]);
    CHECK(reader.endpoints()[0]->serial->port() == left.port);
    CHECK(left.position_queries > left_queries);
}

TEST_CASE("busy_port_is_not_modified", "[realhand_ffg_reader]")
{
    FakeGlove device;
    const int owner = ::open(device.port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    check(owner >= 0, "open non-exclusive device owner");
    termios before{}, after{};
    check(::tcgetattr(owner, &before) == 0, "read original serial configuration");
    bool rejected = false;
    try
    {
        SerialGlove glove(device.port, 460800);
    }
    catch (const std::runtime_error&)
    {
        rejected = true;
    }
    check(rejected, "reject already open non-exclusive serial port");
    check(::tcgetattr(owner, &after) == 0 && ::cfgetospeed(&after) == ::cfgetospeed(&before), "busy port baud unchanged");
    device.reply();
    check(device.version_queries == 0, "no injected probe bytes on busy port");
    ::close(owner);
    {
        SerialGlove glove(device.port, 460800);
    }
    {
        SerialGlove glove(device.port, 460800);
    }
}

TEST_CASE("slow_candidate_occupancy_check_does_not_pause_connected_glove", "[realhand_ffg_reader]")
{
    GloveReader::Clock::time_point now{ 1s };
    FakeGlove left;
    FakeGlove busy(HandSide::Right);
    std::atomic<bool> started{ false }, finished{ false };
    std::promise<void> release;
    const auto released = release.get_future().share();
    GloveReader reader({ left.port, busy.port }, { 460800 },
                       [&](const std::string& path)
                       {
                           if (path != busy.port)
                               return false;
                           started = true;
                           released.wait_for(2s);
                           finished = true;
                           return true;
                       });
    // Give discovery time to start, then keep polling the live glove while the worker is held.
    pump_until(reader, { &left, &busy }, now, [&] { return started.load(); });
    const bool scan_pending = started && !finished;
    const auto queries_before = left.position_queries;
    pump(reader, { &left, &busy }, 400ms, now);
    const bool still_pending = !finished;
    release.set_value();
    REQUIRE(scan_pending);
    CHECK(still_pending);
    CHECK(left.position_queries - queries_before >= 20);
    CHECK(busy.version_queries == 0);
    const auto error = "serial port is already in use: " + busy.port;
    pump_until(reader, { &left, &busy }, now, [&] { return reader.errors()[1] == error; });
    CHECK(reader.endpoints()[0]);
    CHECK_FALSE(reader.endpoints()[1]);
}

TEST_CASE("writes_timeout_when_device_stalls", "[realhand_ffg_reader]")
{
    FakeGlove device;
    SerialGlove glove(device.port, 460800);
    bool timed_out = false;
    for (int i = 0; i < 10000 && !timed_out; ++i)
    {
        try
        {
            glove.send(Command::ForceFeedback, std::vector<uint8_t>(255, 0));
        }
        catch (const std::runtime_error&)
        {
            timed_out = true;
        }
    }
    check(timed_out, "backpressure reaches write timeout");
}
} // namespace
