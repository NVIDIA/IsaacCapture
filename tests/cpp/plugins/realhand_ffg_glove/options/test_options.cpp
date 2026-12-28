// SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <realhand_ffg_glove/realhand_ffg_glove_options.hpp>

#include <cstdlib>
#include <optional>
#include <string>

using namespace plugins::realhand_ffg_glove;

namespace
{
struct Environment
{
    std::string name;
    std::optional<std::string> old;
    Environment(const char* key, const char* value) : name(key)
    {
        if (const char* previous = std::getenv(key))
            old = previous;
        ::setenv(key, value, 1);
    }
    ~Environment()
    {
        if (old)
            ::setenv(name.c_str(), old->c_str(), 1);
        else
            ::unsetenv(name.c_str());
    }
};
}

TEST_CASE("CTS launches with environment defaults and no plugin arguments", "[realhand_ffg_options]")
{
    Environment calibration("REALHAND_FFG_GLOVE_CALIBRATION", "/tmp/human.yml");
    Environment ports("REALHAND_FFG_GLOVE_PORTS", "/dev/ttyUSB0,/dev/ttyUSB1");
    Environment source("REALHAND_FFG_GLOVE_WRIST_SOURCE", "hand_tracking");
    Environment left("REALHAND_FFG_GLOVE_AIM_TO_WRIST_LEFT", "0.1,-0.2,0.3,0,0,0,2");
    Environment right("REALHAND_FFG_GLOVE_AIM_TO_WRIST_RIGHT", "0.2,-0.3,0.4,0,0,2,0");
    const auto options = parse_options({});
    REQUIRE(options.config.calibration_path == "/tmp/human.yml");
    REQUIRE(options.ports == std::vector<std::string>{ "/dev/ttyUSB0", "/dev/ttyUSB1" });
    REQUIRE(options.config.wrist.mode == plugin_utils::WristSourceMode::HandTracking);
    REQUIRE(options.config.wrist.left_aim_to_wrist.position.y == -0.2f);
    REQUIRE(options.config.wrist.left_aim_to_wrist.orientation.w == 1.0f);
    REQUIRE(options.config.wrist.right_aim_to_wrist.position.y == -0.3f);
    REQUIRE(options.config.wrist.right_aim_to_wrist.orientation.z == 1.0f);
    const auto overridden =
        parse_options({ "--calibration=/tmp/other.yml", "--ports=/dev/ttyUSB9", "--wrist-source=controller" });
    REQUIRE(overridden.config.calibration_path == "/tmp/other.yml");
    REQUIRE(overridden.ports == std::vector<std::string>{ "/dev/ttyUSB9" });
    REQUIRE(overridden.config.wrist.mode == plugin_utils::WristSourceMode::Controller);
    const auto cleared = parse_options({ "--calibration=", "--ports=" });
    REQUIRE(cleared.config.calibration_path.empty());
    REQUIRE(cleared.ports.empty());
}

TEST_CASE("Wrist flags take precedence over even malformed environment defaults", "[realhand_ffg_options]")
{
    using Catch::Matchers::ContainsSubstring;
    Environment source("REALHAND_FFG_GLOVE_WRIST_SOURCE", "invalid_mode");
    Environment left("REALHAND_FFG_GLOVE_AIM_TO_WRIST_LEFT", "bad_left");
    Environment right("REALHAND_FFG_GLOVE_AIM_TO_WRIST_RIGHT", "bad_right");
    const std::string mode = "--wrist-source=controller";
    const std::string left_flag = "--left-aim-to-wrist=0.1,0.2,0.3,0,0,0,2";
    const std::string right_flag = "--right-aim-to-wrist=-0.1,0.2,0.3,0,0,0,2";
    CHECK_THROWS_WITH(parse_options({ left_flag, right_flag }),
                      ContainsSubstring("WRIST_SOURCE") && ContainsSubstring("invalid_mode"));
    CHECK_THROWS_WITH(
        parse_options({ mode, right_flag }), ContainsSubstring("AIM_TO_WRIST_LEFT") && ContainsSubstring("bad_left"));
    CHECK_THROWS_WITH(
        parse_options({ mode, left_flag }), ContainsSubstring("AIM_TO_WRIST_RIGHT") && ContainsSubstring("bad_right"));
    const auto options = parse_options({ mode, left_flag, right_flag });
    CHECK(options.config.wrist.mode == plugin_utils::WristSourceMode::Controller);
    CHECK(options.config.wrist.left_aim_to_wrist.position.x == 0.1f);
    CHECK(options.config.wrist.right_aim_to_wrist.position.x == -0.1f);
    CHECK(options.config.wrist.left_aim_to_wrist.orientation.w == 1.0f);
}

TEST_CASE("Unset wrist offsets keep the CTS-tested PICO mount", "[realhand_ffg_options]")
{
    Environment source("REALHAND_FFG_GLOVE_WRIST_SOURCE", "");
    Environment left("REALHAND_FFG_GLOVE_AIM_TO_WRIST_LEFT", "");
    Environment right("REALHAND_FFG_GLOVE_AIM_TO_WRIST_RIGHT", "");
    const auto wrist = parse_options({}).config.wrist;
    CHECK(wrist.mode == plugin_utils::WristSourceMode::Auto);
    CHECK(wrist.left_aim_to_wrist.position.y == -0.051219932099f);
    CHECK(wrist.right_aim_to_wrist.position.y == -0.051219932099f);
    CHECK(wrist.left_aim_to_wrist.position.x == -wrist.right_aim_to_wrist.position.x);
}

TEST_CASE("Malformed options name the flag and value", "[realhand_ffg_options]")
{
    using Catch::Matchers::ContainsSubstring;
    CHECK_THROWS_WITH(parse_options({ "--wrist-source=handtracking" }),
                      ContainsSubstring("--wrist-source") && ContainsSubstring("'handtracking'"));
    CHECK_THROWS_WITH(parse_options({ "--right-aim-to-wrist=0,0,0,0,0,0,0" }),
                      ContainsSubstring("--right-aim-to-wrist") && ContainsSubstring("'0,0,0,0,0,0,0'"));
    CHECK_THROWS_WITH(parse_options({ "--left-aim-to-wrist=1,,2,3,0,0,0,1" }),
                      ContainsSubstring("--left-aim-to-wrist") && ContainsSubstring("'1,,2,3,0,0,0,1'"));
    for (const std::string value : { "1e999", "junk", "0.4", "nan", "2.1", "1.0junk" })
    {
        CHECK_THROWS_WITH(parse_options({ "--hand-scale=" + value }),
                          ContainsSubstring("--hand-scale") && ContainsSubstring("'" + value + "'"));
    }
}

TEST_CASE("Baud-rate parsing rejects malformed and unsupported values", "[realhand_ffg_options]")
{
    for (const auto* value : { "abc", "99999999999", "460800abc", "460800.5", "0", "-1", "115200", "" })
    {
        CAPTURE(value);
        REQUIRE_THROWS_AS(parse_baudrates(value), std::invalid_argument);
    }
    REQUIRE(parse_baudrates("460800,921600") == std::vector<int>{ 460800, 921600 });
    REQUIRE(parse_wrist_source("hand_tracking") == plugin_utils::WristSourceMode::HandTracking);
}
