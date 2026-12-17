// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <remote_device_bridge/latency_stats.hpp>
#include <sys/wait.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

using namespace remote_device_bridge;
using remote_plugin_session::ClockOffsetEstimator;

namespace
{

constexpr int64_t kMs = 1'000'000;

std::string read_file(const std::string& path)
{
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

//! Removes `path` (a file or a directory tree) when the scope ends, also when a failed REQUIRE leaves it early.
struct RemoveOnExit
{
    std::filesystem::path path;
    ~RemoveOnExit()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

} // namespace

TEST_CASE("index_curl_m is the index-tip to wrist distance", "[remote_device_bridge][unit]")
{
    std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> joints{};
    joints[XR_HAND_JOINT_WRIST_EXT].pose.position = { 1.0f, 2.0f, 3.0f };
    joints[XR_HAND_JOINT_INDEX_TIP_EXT].pose.position = { 1.03f, 2.04f, 3.0f };
    joints[XR_HAND_JOINT_PALM_EXT].pose.position = { 9.0f, 9.0f, 9.0f }; // ignored
    REQUIRE(index_curl_m(joints.data()) == Catch::Approx(0.05f).epsilon(1e-4));
}

TEST_CASE("format_clock_stats renders the status line suffix", "[remote_device_bridge][unit]")
{
    ClockOffsetEstimator clock;
    std::vector<int64_t> ages;
    REQUIRE(format_clock_stats(ages, clock) ==
            " | age_ms p50=- p99=- max=- | rtt_ms min=- last=- | offset_ms=0.000 clock=one-way");

    // Offset 5 s, 70 ms each way, then a slower 151 ms exchange.
    clock.add_two_way_sample(0, 70 * kMs - 5'000 * kMs, 71 * kMs - 5'000 * kMs, 141 * kMs);
    clock.add_two_way_sample(1'000 * kMs, 1'080 * kMs - 5'000 * kMs, 1'081 * kMs - 5'000 * kMs, 1'152 * kMs);
    for (int i = 1; i <= 100; ++i)
    {
        ages.push_back(i * kMs / 2); // 0.5 .. 50 ms
    }
    const std::string line = format_clock_stats(ages, clock);
    INFO(line);
    REQUIRE(line ==
            " | age_ms p50=25.0 p99=49.5 max=50.0 | rtt_ms min=140.0 last=151.0 | offset_ms=5000.000 clock=two-way");
}

TEST_CASE("SampleCsv writes any curl_m in full", "[remote_device_bridge][unit]")
{
    // SampleCsvRow::curl_m takes any float, the widest included.
    const std::string path =
        (std::filesystem::temp_directory_path() / ("remote_device_bridge_curl_" + std::to_string(::getpid()) + ".csv"))
            .string();
    const RemoveOnExit remove_csv{ path };
    {
        const SampleCsv csv(path);
        REQUIRE(csv.write({ 1, 2, 3, 4, 5, "hand_left", 6, -std::numeric_limits<float>::max() }));
    }
    const std::string text = read_file(path);
    REQUIRE(text == std::string(SampleCsv::kHeader) +
                        "1,2,3,4,0.000,hand_left,6,-340282346638528859811704183484516925440.00000\n");
}

TEST_CASE("SampleCsv writes the header once and forked clients append rows", "[remote_device_bridge][unit]")
{
    const SampleCsvRow row{ 1'000'000'123, 1'000'000'100, 42'000, 999'930'000, 70'123'456, "hand_right", 17, 0.08765f };
    const std::string line = "1000000123,1000000100,42000,999930000,70.123,hand_right,17,0.08765\n";
    // A schema row: no curl, and a collection id that needs RFC 4180 quoting.
    const SampleCsvRow schema_row{ 5, 4, 3, 2, 1'500'000, "schema:a,\"b\"", 9, std::nullopt };
    const std::string schema_line = "5,4,3,2,1.500,\"schema:a,\"\"b\"\"\",9,\n";

    const std::string path =
        (std::filesystem::temp_directory_path() / ("remote_device_bridge_csv_" + std::to_string(::getpid()) + ".csv"))
            .string();
    const RemoveOnExit remove_csv{ path };
    {
        const SampleCsv csv(path);
        REQUIRE(csv.write(row));
        REQUIRE(csv.write(schema_row));
        const pid_t pid = fork();
        if (pid == 0)
        {
            csv.write(row); // a forked client appends through the inherited descriptor
            _exit(0);
        }
        REQUIRE(pid > 0);
        int status = 0;
        REQUIRE(waitpid(pid, &status, 0) == pid);
    }
    REQUIRE(read_file(path) == std::string(SampleCsv::kHeader) + line + schema_line + line);
    REQUIRE(std::string(SampleCsv::kHeader) ==
            "push_mono_ns,recv_mono_ns,capture_sender_ns,capture_mapped_ns,age_ms,channel,seq,curl\n");

    REQUIRE_THROWS_AS(SampleCsv("/nonexistent_dir/x.csv"), std::runtime_error);
}
