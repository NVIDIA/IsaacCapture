// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_source.hpp>
#include <catch2/catch_test_macros.hpp>
#include <media_bridge/receiver/settings.hpp>

TEST_CASE("Receiver requires explicit matching identities and stream names", "[settings]")
{
    core::camera::CameraConfig config;
    config.id = "remote-head";
    config.backend = "media-bridge";
    config.options = { { "url", "tcp://127.0.0.1:1/viewer" },
                       { "publisher", "sender" },
                       { "camera", "head" },
                       { "streams", "left,right" } };
    SECTION("Unknown transport is a configuration error")
    {
        config.options["transport"] = "not-a-backend";
    }
    SECTION("Publisher is required")
    {
        config.options.erase("publisher");
    }
    SECTION("Camera is required")
    {
        config.options.erase("camera");
    }
    SECTION("Stream discovery is not implicit")
    {
        config.options.erase("streams");
    }
    SECTION("Camera cannot contain a slash")
    {
        config.options["camera"] = "head/left";
    }
    SECTION("Stream cannot repeat the camera")
    {
        config.options["streams"] = "head/left";
    }
    SECTION("Duplicate streams")
    {
        config.options["streams"] = "left,left";
    }
    SECTION("Empty stream")
    {
        config.options["streams"] = "left, ,right";
    }
    SECTION("Trailing comma")
    {
        config.options["streams"] = "left,";
    }
    SECTION("Unknown legacy tracks")
    {
        config.options["tracks"] = "head/left";
    }
    SECTION("Valid settings need no connection or decoder")
    {
        const auto settings = plugins::media_bridge::receiver_settings(config);
        REQUIRE(settings.transport);
        REQUIRE(settings.publisher == "sender");
        REQUIRE(settings.tracks == std::vector<std::string>{ "head/left", "head/right" });
        return;
    }
    REQUIRE_THROWS_AS(plugins::media_bridge::receiver_settings(config), std::invalid_argument);
}
