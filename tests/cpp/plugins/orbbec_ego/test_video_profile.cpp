// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "video_profile.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <ego_camera/ego_camera.hpp>
#include <libobsensor/ObSensor.hpp>

namespace
{
using plugins::ego::detail::matching_video_frame;
using plugins::ego::detail::VideoProfile;
using plugins::ego::detail::VideoProfiles;
using plugins::ego::detail::VideoStartupReadiness;

constexpr auto left = core::OrbbecEgoCameraStream_ColorLeft;
constexpr auto right = core::OrbbecEgoCameraStream_ColorRight;
constexpr VideoProfile expected{ 640, 480, 30, OB_FORMAT_RGB };

std::shared_ptr<ob::FrameSet> frames_with_eye(OBFrameType frame_type, OBStreamType stream_type, VideoProfile profile)
{
    auto frame = ob::FrameFactory::createVideoFrame(frame_type, profile.format, profile.width, profile.height);
    ob_error* error = nullptr;
    const auto* sdk_profile =
        ob_create_video_stream_profile(stream_type, profile.format, profile.width, profile.height, profile.fps, &error);
    ob::Error::handle(&error);
    frame->setStreamProfile(std::make_shared<ob::VideoStreamProfile>(sdk_profile));
    const auto frames = ob::FrameFactory::createFrameSet();
    frames->pushFrame(frame);
    return frames;
}

} // namespace

TEST_CASE("EGO video readiness requires matching frames from every configured eye", "[ego][profile][reconnect]")
{
    VideoStartupReadiness readiness(VideoProfiles{ { left, expected }, { right, expected } });
    const auto left_frames = frames_with_eye(OB_FRAME_COLOR_LEFT, OB_STREAM_COLOR_LEFT, expected);
    CHECK_FALSE(matching_video_frame(*left_frames, right, expected));
    readiness.observe(*left_frames);
    int cancellation_checks = 0;
    CHECK_THROWS_AS(readiness.wait([&] { return ++cancellation_checks > 1; }), plugins::ego::CaptureCancelled);

    const auto right_frames = frames_with_eye(OB_FRAME_COLOR_RIGHT, OB_STREAM_COLOR_RIGHT, expected);
    readiness.observe(*right_frames);
    CHECK_NOTHROW(readiness.wait([] { return false; }));
}

TEST_CASE("EGO video readiness reports mismatched frame profiles", "[ego][profile][reconnect]")
{
    VideoStartupReadiness readiness(VideoProfiles{ { left, expected }, { right, expected } });
    const VideoProfile wrong_fps{ expected.width, expected.height, 60, expected.format };
    const auto frames = frames_with_eye(OB_FRAME_COLOR_LEFT, OB_STREAM_COLOR_LEFT, wrong_fps);
    readiness.observe(*frames);
    CHECK_THROWS_MATCHES(readiness.wait([] { return false; }), std::runtime_error,
                         Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("ColorLeft") &&
                                                         Catch::Matchers::ContainsSubstring("640x480@60")));
}
