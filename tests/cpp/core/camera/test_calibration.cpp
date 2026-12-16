// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/calibration.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

using namespace core::camera;
using Catch::Matchers::ContainsSubstring;

namespace
{

class TemporaryDirectory
{
public:
    TemporaryDirectory()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "camera_calibration_XXXXXX").string();
        REQUIRE(::mkdtemp(pattern.data()) != nullptr);
        m_path = pattern;
    }

    ~TemporaryDirectory()
    {
        std::error_code ignored;
        std::filesystem::remove_all(m_path, ignored);
    }

    // Writes a calibration file and returns its path.
    std::string write(const std::string& text) const
    {
        const std::string path = (m_path / "head.yaml").string();
        std::ofstream(path) << text;
        return path;
    }

private:
    std::filesystem::path m_path;
};

// A camera `head` with the streams `head/left` and `head/right`, which says nothing of its lenses.
GroupDescription stereo_camera()
{
    GroupDescription group;
    group.id = "head";
    for (const char* name : { "left", "right" })
    {
        StreamDescription stream;
        stream.id = group.id + "/" + name;
        stream.width = 1280;
        stream.height = 720;
        group.streams.push_back(stream);
    }
    return group;
}

const char* const LEFT_LENS =
    "    width: 1280\n"
    "    height: 720\n"
    "    intrinsics:\n"
    "      fx: 641.5\n"
    "      fy: 640.25\n"
    "      cx: 639.5\n"
    "      cy: 359.5\n";

} // namespace

TEST_CASE("a calibration file gives the lens and the pose of a camera's streams", "[unit][camera][calibration]")
{
    TemporaryDirectory directory;
    const Calibration calibration =
        load_calibration_file(directory.write(std::string("streams:\n  left:\n") + LEFT_LENS +
                                              "      distortion_model: opencv\n"
                                              "      distortion: [0.1, -0.2, 0.001, 0.002, 0.03]\n"
                                              "    pose:\n"
                                              "      position: [0, 0, 0]\n"
                                              "      orientation: [0, 0, 0, 1]\n"
                                              "  right:\n"
                                              "    pose:\n"
                                              "      position: [0.05, 0.0, 0.0]\n"
                                              "      orientation: [0.0, 0.0, 0.0, 1.0]\n"));
    REQUIRE(calibration.size() == 2);

    const StreamCalibration& left = calibration.at("left");
    REQUIRE(left.width == 1280);
    REQUIRE(left.height == 720);
    REQUIRE(left.intrinsics.has_value());
    REQUIRE(left.intrinsics->fx == 641.5);
    REQUIRE(left.intrinsics->fy == 640.25);
    REQUIRE(left.intrinsics->cx == 639.5);
    REQUIRE(left.intrinsics->cy == 359.5);
    REQUIRE(left.intrinsics->distortion_model == DistortionModel::OPENCV);
    REQUIRE(left.intrinsics->distortion == std::vector<double>{ 0.1, -0.2, 0.001, 0.002, 0.03 });
    REQUIRE(left.pose.has_value());

    // A stream may have a pose alone, and then needs no image size.
    const StreamCalibration& right = calibration.at("right");
    REQUIRE_FALSE(right.intrinsics.has_value());
    REQUIRE(right.pose->position == std::array<double, 3>{ 0.05, 0.0, 0.0 });
    REQUIRE(right.pose->orientation == std::array<double, 4>{ 0.0, 0.0, 0.0, 1.0 });

    // An orientation written to a few decimals is taken as the rotation it is close to.
    const Calibration rounded = load_calibration_file(directory.write(
        "streams:\n  left:\n    pose:\n      position: [0, 0, 0]\n      orientation: [0.0, 0.71, 0.0, 0.71]\n"));
    const std::array<double, 4>& turned = rounded.at("left").pose->orientation;
    REQUIRE(std::abs(turned[1] * turned[1] + turned[3] * turned[3] - 1.0) < 1e-12);
    REQUIRE(turned[1] == turned[3]);

    // A lens without a model is an ideal pinhole, and a fisheye is named as OpenCV names it.
    const std::string pinhole = std::string("streams:\n  left:\n") + LEFT_LENS;
    REQUIRE(load_calibration_file(directory.write(pinhole)).at("left").intrinsics->distortion_model ==
            DistortionModel::NONE);
    const Calibration fisheye = load_calibration_file(
        directory.write(pinhole + "      distortion_model: fisheye\n      distortion: [0.1, 0.2, 0.3, 0.4]\n"));
    REQUIRE(fisheye.at("left").intrinsics->distortion_model == DistortionModel::FISHEYE);
    REQUIRE(fisheye.at("left").intrinsics->distortion.size() == 4);
}

TEST_CASE("a calibration file that cannot be used is refused with its line", "[unit][camera][calibration]")
{
    TemporaryDirectory directory;
    const auto refusal = [&directory](const std::string& text)
    {
        try
        {
            load_calibration_file(directory.write(text));
        }
        catch (const std::invalid_argument& error)
        {
            return std::string(error.what());
        }
        return std::string("it was read");
    };
    const std::string left = std::string("streams:\n  left:\n") + LEFT_LENS;

    REQUIRE_THROWS_WITH(load_calibration_file("/nonexistent/head.yaml"),
                        ContainsSubstring("/nonexistent/head.yaml: the calibration file cannot be read"));
    REQUIRE_THAT(refusal("streams: [\n"), ContainsSubstring("not valid YAML"));
    REQUIRE_THAT(refusal("left:\n  pose: {}\n"), ContainsSubstring("starts with `streams:`"));
    REQUIRE_THAT(refusal("streams: {}\n"), ContainsSubstring("lists streams by name"));
    REQUIRE_THAT(refusal("streams:\n  left: {}\n"), ContainsSubstring("needs `intrinsics`, a `pose` or both"));

    // A name the file's form does not have is a mistake, not something to pass over.
    REQUIRE_THAT(
        refusal(left + "cameras: {}\n"), ContainsSubstring("head.yaml:10: a calibration has no entry 'cameras'"));
    REQUIRE_THAT(refusal(left + "    shutter: global\n"), ContainsSubstring("stream 'left' has no entry 'shutter'"));
    REQUIRE_THAT(refusal(left + "      k1: 0.1\n"),
                 ContainsSubstring("head.yaml:10: `intrinsics` of stream 'left' has no entry 'k1'"));

    // Intrinsics are whole, and say which image they are for.
    REQUIRE_THAT(refusal("streams:\n  left:\n    intrinsics:\n      fx: 600\n      fy: 600\n      cx: 320\n"),
                 ContainsSubstring("`intrinsics` of stream 'left' needs `cy`"));
    REQUIRE_THAT(
        refusal("streams:\n  left:\n    intrinsics:\n      fx: wide\n      fy: 600\n      cx: 320\n      cy: 240\n"),
        ContainsSubstring("head.yaml:4: `fx` of `intrinsics` of stream 'left' takes a number of pixels"));
    REQUIRE_THAT(
        refusal("streams:\n  left:\n    intrinsics:\n      fx: 600\n      fy: 600\n      cx: 320\n      cy: 240\n"),
        ContainsSubstring("stream 'left' needs `width`"));
    REQUIRE_THAT(refusal(left + "      distortion_model: brown\n"), ContainsSubstring("`none`, `opencv` or `fisheye`"));
    REQUIRE_THAT(refusal(left + "      distortion: 0.1\n"), ContainsSubstring("takes a list of numbers"));

    // A pose is a position and an orientation, of three and four numbers.
    REQUIRE_THAT(refusal("streams:\n  left:\n    pose:\n      position: [0, 0, 0]\n"),
                 ContainsSubstring("`pose` of stream 'left' needs `orientation`"));
    REQUIRE_THAT(refusal("streams:\n  left:\n    pose:\n      position: [0, 0]\n      orientation: [0, 0, 0, 1]\n"),
                 ContainsSubstring("takes three numbers of metres"));

    // Numbers that are not a lens or a rotation are found when the file is read, whether or
    // not the camera is there.
    const std::string pose = "streams:\n  left:\n    pose:\n      position: [0, 0, 0]\n      orientation: ";
    REQUIRE_THAT(refusal(pose + "[0, 0, 0, 0]\n"),
                 ContainsSubstring("head.yaml:4: `orientation` of stream 'left' is not a rotation"));
    REQUIRE_THAT(refusal(pose + "[0, 0, 0.5, 1]\n"), ContainsSubstring("is not a rotation"));
    REQUIRE_THAT(refusal(pose + "[0, 0, .nan, 1]\n"), ContainsSubstring("is not a rotation"));
    REQUIRE_THAT(refusal("streams:\n  left:\n    width: 64\n    height: 48\n    intrinsics:\n      fx: 0\n"
                         "      fy: 600\n      cx: 320\n      cy: 240\n"),
                 ContainsSubstring("`intrinsics` of stream 'left' needs focal lengths above zero"));
    REQUIRE_THAT(refusal(left + "      distortion_model: opencv\n      distortion: [0.1, 0.2, 0.3]\n"),
                 ContainsSubstring("needs as many distortion coefficients as its lens model has"));
    REQUIRE_THAT(refusal(left + "      distortion: [0.1, 0.2, 0.3, 0.4]\n"),
                 ContainsSubstring("needs as many distortion coefficients as its lens model has"));
}

TEST_CASE("a calibration takes the place of what a camera says of its streams", "[unit][camera][calibration]")
{
    Calibration calibration;
    calibration["left"].width = 1280;
    calibration["left"].height = 720;
    calibration["left"].intrinsics = Intrinsics{ 641.5, 640.25, 639.5, 359.5, DistortionModel::NONE, {} };
    calibration["right"].pose = Pose{ { 0.05, 0.0, 0.0 }, { 0.0, 0.0, 0.0, 1.0 } };

    // A camera that says nothing gets what the file says, stream by stream.
    GroupDescription group = stereo_camera();
    apply_calibration(calibration, group);
    REQUIRE(group.streams[0].intrinsics->fx == 641.5);
    REQUIRE_FALSE(group.streams[0].pose.has_value());
    REQUIRE_FALSE(group.streams[1].intrinsics.has_value());
    REQUIRE(group.streams[1].pose->position[0] == 0.05);

    // What the camera says itself gives way to the file, and stays where the file is silent.
    GroupDescription knowing = stereo_camera();
    knowing.streams[0].intrinsics = Intrinsics{ 600.0, 600.0, 640.0, 360.0, DistortionModel::NONE, {} };
    knowing.streams[1].intrinsics = Intrinsics{ 601.0, 601.0, 640.0, 360.0, DistortionModel::NONE, {} };
    apply_calibration(calibration, knowing);
    REQUIRE(knowing.streams[0].intrinsics->fx == 641.5);
    REQUIRE(knowing.streams[1].intrinsics->fx == 601.0);

    // No calibration changes nothing.
    GroupDescription plain = stereo_camera();
    apply_calibration({}, plain);
    REQUIRE_FALSE(plain.streams[0].intrinsics.has_value());
}

TEST_CASE("a calibration that is not for the camera's streams is refused", "[unit][camera][calibration]")
{
    // A stream the camera does not have: the message says which it has.
    Calibration misnamed;
    misnamed["lef"].pose = Pose{};
    GroupDescription group = stereo_camera();
    REQUIRE_THROWS_WITH(
        apply_calibration(misnamed, group),
        ContainsSubstring("names a stream 'lef'") && ContainsSubstring("the camera publishes head/left, head/right"));

    // Intrinsics are for the image they were measured on: another size has another lens.
    Calibration other_size;
    other_size["left"].width = 1920;
    other_size["left"].height = 1080;
    other_size["left"].intrinsics = Intrinsics{ 960.0, 960.0, 959.5, 539.5, DistortionModel::NONE, {} };
    REQUIRE_THROWS_WITH(apply_calibration(other_size, group),
                        ContainsSubstring("are for an image of 1920x1080, and the camera publishes 1280x720"));
    REQUIRE_FALSE(group.streams[0].intrinsics.has_value());
}
