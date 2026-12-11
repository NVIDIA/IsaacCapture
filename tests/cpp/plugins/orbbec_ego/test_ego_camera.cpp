// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "calibration.hpp"
#include "cancellation.hpp"
#include "metadata_sink.hpp"
#include "sdk_timestamp.hpp"
#include "temporary_directory.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <ego_camera/ego_camera.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{

class RecordingMetadataSink final : public plugins::ego::IMetadataSink
{
public:
    void on_frame_metadata(const plugins::ego::CapturedFrame& frame) override
    {
        frames.push_back(frame);
    }
    std::vector<plugins::ego::CapturedFrame> frames;
};

void append_nal(std::vector<uint8_t>& bytes, std::initializer_list<uint8_t> header, const std::string& payload = {})
{
    bytes.insert(bytes.end(), { 0, 0, 0, 1 });
    bytes.insert(bytes.end(), header);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
}

std::vector<uint8_t> parameterized_idr(core::OrbbecEgoPixelFormat format)
{
    std::vector<uint8_t> bytes;
    if (format == core::OrbbecEgoPixelFormat_H264)
    {
        append_nal(bytes, { 0x67, 0x01 });
        append_nal(bytes, { 0x68, 0x01 });
        append_nal(bytes, { 0x65, 0x01 });
    }
    else
    {
        append_nal(bytes, { 0x40, 0x01, 0x01 });
        append_nal(bytes, { 0x42, 0x01, 0x01 });
        append_nal(bytes, { 0x44, 0x01, 0x01 });
        append_nal(bytes, { 0x26, 0x01, 0x01 });
    }
    return bytes;
}

// Firmware payload strings retain vendor bytes; only API names use Ego.
void append_sei(std::vector<uint8_t>& bytes,
                core::OrbbecEgoPixelFormat format,
                const std::string& payload,
                bool suffix = false)
{
    if (format == core::OrbbecEgoPixelFormat_H264)
        append_nal(bytes, { 0x06, 0x05, static_cast<uint8_t>(payload.size()) }, payload);
    else
        append_nal(bytes,
                   { static_cast<uint8_t>(suffix ? 0x50 : 0x4e), 0x01, 0x05, static_cast<uint8_t>(payload.size()) },
                   payload);
    bytes.push_back(0x80);
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
}

std::vector<plugins::ego::StreamConfig> stereo_outputs(const std::filesystem::path& left,
                                                       core::OrbbecEgoPixelFormat format = core::OrbbecEgoPixelFormat_Mjpg)
{
    const auto right = left.parent_path() / ("right-" + left.filename().string());
    return { { core::OrbbecEgoCameraStream_ColorLeft, left.string(), format },
             { core::OrbbecEgoCameraStream_ColorRight, right.string(), format } };
}

} // namespace

TEST_CASE("EGO SDK timestamps reject conversion overflow without losing the raw value", "[ego][timing]")
{
    constexpr auto maximum_us = static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 1000);
    CHECK(plugins::ego::sdk_timestamp_ns(0) == 0);
    CHECK(plugins::ego::sdk_timestamp_ns(123456789) == 123456789000);
    CHECK(plugins::ego::sdk_timestamp_ns(maximum_us) == static_cast<int64_t>(maximum_us) * 1000);
    for (const auto invalid_us : { maximum_us + 1, std::numeric_limits<uint64_t>::max() })
    {
        CHECK_THROWS_MATCHES(plugins::ego::sdk_timestamp_ns(invalid_us), std::overflow_error,
                             Catch::Matchers::Message("EGO SDK timestamp_us=" + std::to_string(invalid_us) +
                                                      " exceeds int64 nanosecond range"));
    }
}

TEST_CASE("EGO IMU YAML preserves the SDK transform direction and reports meters", "[ego][calibration]")
{
    const std::string yaml = R"(%YAML:1.0
---
cam0:
  T_cam_imu:
    - [0, -1, 0, 48] # IMU x points down in the camera
    - [1, 0, 0, 5]
    - [0, 0, 1, -21.84]
    - [0, 0, 0, 1]
  resolution: [1600, 1300]
cam1:
  T_cam_imu: [[1, 0, 0, 999], [0, 1, 0, 999], [0, 0, 1, 999], [0, 0, 0, 1]]
imu0:
  C_gyro_i: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
)";
    core::OrbbecEgoCalibrationT calibration;
    calibration.color_left = std::make_shared<core::OrbbecEgoCameraIntrinsicsT>();
    calibration.color_left->width = 1600;
    calibration.color_left->height = 1300;
    const auto color_left = calibration.color_left;
    const OBExtrinsic sdk_transform{ { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, { 7, 8, 9 } };
    std::shared_ptr<core::OrbbecEgoExtrinsicsT> preserved;
    SECTION("both IMU fields are missing")
    {
    }
    SECTION("image profile does not change the IMU rigid transform")
    {
        calibration.color_left->width = 640;
        calibration.color_left->height = 480;
    }
    SECTION("SDK accelerometer extrinsics are preserved")
    {
        preserved = plugins::ego::sdk_extrinsics(sdk_transform);
        REQUIRE(preserved);
        calibration.accel_to_left = preserved;
    }
    SECTION("SDK gyroscope extrinsics are preserved")
    {
        preserved = plugins::ego::sdk_extrinsics(sdk_transform);
        REQUIRE(preserved);
        calibration.gyro_to_left = preserved;
    }
    REQUIRE_NOTHROW(plugins::ego::populate_imu_calibration_from_yaml(yaml, calibration));
    REQUIRE(calibration.accel_to_left);
    REQUIRE(calibration.gyro_to_left);
    for (const auto& extrinsics : { calibration.accel_to_left, calibration.gyro_to_left })
    {
        if (extrinsics == preserved)
        {
            CHECK(extrinsics->source == core::OrbbecEgoCalibrationSource_Sdk);
            CHECK(extrinsics->pose->position().x() == Catch::Approx(0.007));
            continue;
        }
        REQUIRE(extrinsics->pose);
        CHECK(extrinsics->source == core::OrbbecEgoCalibrationSource_ImuYaml);
        const auto& pose = *extrinsics->pose;
        CHECK(pose.orientation().z() == Catch::Approx(0.70710678));
        CHECK(pose.orientation().w() == Catch::Approx(0.70710678));
        CHECK(pose.position().x() == Catch::Approx(0.048));
        CHECK(pose.position().y() == Catch::Approx(0.005));
        CHECK(pose.position().z() == Catch::Approx(-0.02184));
    }
    CHECK(calibration.color_left == color_left);
}

TEST_CASE("EGO IMU YAML rejects invalid transforms without partial updates", "[ego][calibration]")
{
    std::string yaml = "cam0:\n  T_cam_imu: [[0,-1,0,48], [1,0,0,5], [0,0,1,-21.84], [0,0,0,1]]\n";
    std::string expected = "cam0.T_cam_imu";
    SECTION("malformed YAML")
    {
        expected = "yaml-cpp";
        yaml = "cam0: [";
    }
    SECTION("missing cam0 is never replaced with another camera")
    {
        expected = "IMU.cam0";
        yaml.replace(0, 4, "cam1");
    }
    SECTION("missing transform")
    {
        yaml = "cam0: {resolution: [1600,1300]}";
    }
    SECTION("three rows")
    {
        yaml = "cam0: {T_cam_imu: [[1,0,0,1], [0,1,0,2], [0,0,1,3]]}";
    }
    SECTION("ragged matrix")
    {
        yaml = "cam0: {T_cam_imu: [[1,0,0], [0,1,0,2], [0,0,1,3], [0,0,0,1]]}";
    }
    SECTION("non-numeric element")
    {
        yaml = "cam0: {T_cam_imu: [[1,0,0,bad], [0,1,0,2], [0,0,1,3], [0,0,0,1]]}";
    }
    SECTION("infinite translation")
    {
        yaml = "cam0: {T_cam_imu: [[1,0,0,.inf], [0,1,0,2], [0,0,1,3], [0,0,0,1]]}";
    }
    SECTION("NaN rotation")
    {
        yaml = "cam0: {T_cam_imu: [[.nan,0,0,1], [0,1,0,2], [0,0,1,3], [0,0,0,1]]}";
    }
    SECTION("float overflow")
    {
        yaml = "cam0: {T_cam_imu: [[1,0,0,1e100], [0,1,0,2], [0,0,1,3], [0,0,0,1]]}";
    }
    SECTION("non-homogeneous bottom row")
    {
        yaml = "cam0: {T_cam_imu: [[1,0,0,1], [0,1,0,2], [0,0,1,3], [1,0,0,1]]}";
    }
    SECTION("scaled rotation")
    {
        yaml = "cam0: {T_cam_imu: [[2,0,0,1], [0,1,0,2], [0,0,1,3], [0,0,0,1]]}";
    }
    SECTION("reflection")
    {
        yaml = "cam0: {T_cam_imu: [[-1,0,0,1], [0,1,0,2], [0,0,1,3], [0,0,0,1]]}";
    }
    SECTION("duplicate camera")
    {
        expected = "duplicate field";
        yaml += yaml;
    }
    SECTION("duplicate transform")
    {
        expected = "duplicate field";
        yaml += "  T_cam_imu: [[1,0,0,1], [0,1,0,2], [0,0,1,3], [0,0,0,1]]\n";
    }
    SECTION("multiple documents")
    {
        expected = "expected exactly one YAML document";
        yaml += "---\n" + yaml;
    }
    core::OrbbecEgoCalibrationT calibration;
    calibration.color_left = std::make_shared<core::OrbbecEgoCameraIntrinsicsT>();
    calibration.color_left->width = 1600;
    calibration.color_left->height = 1300;
    calibration.accel_to_left = plugins::ego::sdk_extrinsics({ { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, { 7, 8, 9 } });
    const auto accel = calibration.accel_to_left;
    REQUIRE(accel);
    CHECK_THROWS_MATCHES(plugins::ego::populate_imu_calibration_from_yaml(yaml, calibration),
                         plugins::ego::CalibrationYamlError,
                         Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(expected)));
    CHECK(calibration.accel_to_left == accel);
    CHECK(calibration.accel_to_left->pose->position().x() == Catch::Approx(0.007));
    CHECK_FALSE(calibration.gyro_to_left);
}

namespace
{
const std::string_view left_yaml = R"(  - id: cam_0
    image_width: 1600
    image_height: 1300
    distortion_model: KB
    intrinsics: {fx: 507, fy: 508, cx: 808, cy: 657}
    distortion: {k4: 4, k2: 2, k1: 1, k3: 3}
    extrinsics:
      rotation: [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
      translation: [10, 5, 4]
)";
const std::string_view right_yaml = R"(  - id: cam_1
    image_width: 1600
    image_height: 1300
    distortion_model: KB
    intrinsics: {fx: 503, fy: 504, cx: 816, cy: 646}
    distortion: {p2: 8, k4: 4, k3: 3, k1: 1, p1: 7, k2: 2, k6: 6, k5: 5}
    extrinsics:
      rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
      translation: [-120, 2, 3]
)";
} // namespace

TEST_CASE("EGO stereo YAML uses camera IDs and the SDK's coefficient and transform conventions", "[ego][calibration]")
{
    std::string yaml = "cameras:\n";
    SECTION("left entry first")
    {
        yaml.append(left_yaml).append(right_yaml);
    }
    SECTION("right entry first")
    {
        yaml.append(right_yaml).append(left_yaml);
    }
    core::OrbbecEgoCalibrationT calibration;
    REQUIRE_NOTHROW(plugins::ego::populate_stereo_calibration_from_yaml(yaml, calibration));
    REQUIRE(calibration.color_left);
    REQUIRE(calibration.color_right);
    REQUIRE(calibration.left_to_right);
    CHECK(calibration.color_left->fx == 507);
    CHECK(calibration.color_right->fx == 503);
    REQUIRE(calibration.color_left->coefficients);
    REQUIRE(calibration.color_right->coefficients);
    CHECK(calibration.color_left->source == core::OrbbecEgoCalibrationSource_AlignmentYaml);
    CHECK(calibration.color_right->model == core::OrbbecEgoDistortionModel_KannalaBrandt4);
    CHECK(calibration.color_left->coefficients->k4() == 4);
    CHECK(calibration.color_left->coefficients->p1() == 0);
    CHECK(calibration.color_right->coefficients->p1() == 7);
    CHECK(calibration.color_right->coefficients->k6() == 6);
    REQUIRE(calibration.left_to_right->pose);
    CHECK(calibration.left_to_right->source == core::OrbbecEgoCalibrationSource_AlignmentYaml);
    const auto& pose = *calibration.left_to_right->pose;
    CHECK(pose.orientation().z() == Catch::Approx(-0.70710678));
    CHECK(pose.orientation().w() == Catch::Approx(0.70710678));
    CHECK(pose.position().x() == Catch::Approx(-0.125));
    CHECK(pose.position().y() == Catch::Approx(0.012));
    CHECK(pose.position().z() == Catch::Approx(-0.001));
}

TEST_CASE("EGO stereo YAML fills only missing SDK fields", "[ego][calibration]")
{
    std::string yaml = "cameras:\n";
    yaml.append(left_yaml).append(right_yaml.substr(0, right_yaml.find("    extrinsics:")));
    core::OrbbecEgoCalibrationT calibration;
    OBCalibrationParam sdk{};
    sdk.intrinsics[OB_SENSOR_COLOR_LEFT] = { 600, 601, 810, 650, 1600, 1300 };
    calibration.color_left = plugins::ego::sdk_intrinsics(sdk, OB_SENSOR_COLOR_LEFT);
    REQUIRE(calibration.color_left);
    sdk.intrinsics[OB_SENSOR_COLOR_RIGHT] = sdk.intrinsics[OB_SENSOR_COLOR_LEFT];
    sdk.distortion[OB_SENSOR_COLOR_RIGHT].k1 = std::numeric_limits<float>::quiet_NaN();
    calibration.color_right = plugins::ego::sdk_intrinsics(sdk, OB_SENSOR_COLOR_RIGHT);
    CHECK_FALSE(calibration.color_right);
    REQUIRE_NOTHROW(plugins::ego::populate_stereo_calibration_from_yaml(yaml, calibration));
    CHECK(calibration.color_left->source == core::OrbbecEgoCalibrationSource_Sdk);
    CHECK(calibration.color_left->fx == 600);
    REQUIRE(calibration.color_right);
    CHECK(calibration.color_right->source == core::OrbbecEgoCalibrationSource_AlignmentYaml);
    CHECK(calibration.color_right->fx == 503);
    CHECK_FALSE(calibration.left_to_right);
}

TEST_CASE("EGO reconnect verifies the geometry published at startup", "[ego][calibration]")
{
    core::OrbbecEgoCalibrationT saved, observed;
    std::string yaml = "cameras:\n";
    yaml.append(left_yaml).append(right_yaml);
    plugins::ego::populate_stereo_calibration_from_yaml(yaml, saved);
    plugins::ego::populate_stereo_calibration_from_yaml(yaml, observed);
    saved.color_right.reset();
    observed.color_left->source = core::OrbbecEgoCalibrationSource_Sdk;
    const auto pose = *observed.left_to_right->pose;
    const auto& q = pose.orientation();
    observed.left_to_right->pose =
        std::make_shared<core::Pose>(pose.position(), core::Quaternion(-q.x(), -q.y(), -q.z(), -q.w()));
    CHECK_NOTHROW(plugins::ego::verify_reconnected_calibration(saved, observed));
    observed.color_left->fx += 1;
    CHECK_THROWS_WITH(
        plugins::ego::verify_reconnected_calibration(saved, observed), "camera calibration changed: color_left");
    observed.color_left.reset();
    CHECK_THROWS_WITH(plugins::ego::verify_reconnected_calibration(saved, observed),
                      "cannot verify missing calibration field color_left");
    observed.left_to_right->pose = std::make_shared<core::Pose>(core::Point(1, 0, 0), q);
    CHECK_THROWS_WITH(
        plugins::ego::verify_reconnected_calibration(saved, observed), "camera calibration changed: left_to_right");
}

TEST_CASE("EGO stereo YAML identifies invalid fields without partially updating calibration", "[ego][calibration]")
{
    std::string yaml = "cameras:\n";
    yaml.append(left_yaml).append(right_yaml);
    std::string expected;
    SECTION("duplicate camera ID")
    {
        yaml.append(right_yaml);
        expected = "duplicate id 'cam_1'";
    }
    SECTION("missing camera ID")
    {
        yaml.replace(yaml.find("id: cam_1"), 9, "id: unrelated");
        expected = "missing id 'cam_1'";
    }
    SECTION("invalid image dimension")
    {
        yaml.replace(yaml.find("image_height: 1300"), 18, "image_height: -1");
        expected = "cameras.cam_0.image_height";
    }
    SECTION("unknown distortion model")
    {
        yaml.replace(yaml.find("distortion_model: KB"), 20, "distortion_model: other");
        expected = "cameras.cam_0.distortion_model";
    }
    SECTION("malformed rotation")
    {
        yaml.replace(yaml.find("rotation: [[1, 0"), 16, "rotation: [[1");
        expected = "cameras.cam_1.extrinsics.rotation";
    }
    core::OrbbecEgoCalibrationT calibration;
    auto gyro = std::make_shared<core::OrbbecEgoExtrinsicsT>();
    calibration.gyro_to_left = gyro;
    REQUIRE_THROWS_MATCHES(plugins::ego::populate_stereo_calibration_from_yaml(yaml, calibration),
                           plugins::ego::CalibrationYamlError,
                           Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(expected)));
    CHECK_FALSE(calibration.color_left);
    CHECK_FALSE(calibration.color_right);
    CHECK_FALSE(calibration.left_to_right);
    CHECK(calibration.gyro_to_left == gyro);
}

TEST_CASE("EGO FrameSink writes raw MJPEG and forwards metadata", "[ego][writer][metadata]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "isaacteleop_ego_camera_test.mjpg";
    auto metadata_sink = std::make_unique<RecordingMetadataSink>();
    auto* metadata_sink_ptr = metadata_sink.get();
    {
        plugins::ego::FrameSink sink(stereo_outputs(output), std::move(metadata_sink));
        plugins::ego::CapturedFrame frame;
        frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
        frame.metadata.sequence_number = 42;
        frame.metadata.width = 1280;
        frame.metadata.height = 720;
        frame.metadata.fps = 30;
        frame.metadata.pixel_format = core::OrbbecEgoPixelFormat_Mjpg;
        frame.encoded_data = { 0xff, 0xd8, 0x01, 0x02, 0xff, 0xd9 };
        frame.sample_time_local_common_clock_ns = 100;
        frame.sample_time_raw_device_clock_ns = 200;
        sink.on_frame(frame);
        REQUIRE(metadata_sink_ptr->frames.size() == 1);
        REQUIRE(metadata_sink_ptr->frames.front().metadata.sequence_number == 42);
    }

    std::ifstream input(output, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    REQUIRE(bytes.size() == 6);
    REQUIRE(static_cast<uint8_t>(bytes.front()) == 0xff);
    REQUIRE(static_cast<uint8_t>(bytes.back()) == 0xd9);
}

TEST_CASE("EGO metadata sink composition forwards events and closes both sinks on failure", "[ego][metadata]")
{
    class TestSink final : public plugins::ego::IMetadataSink
    {
    public:
        explicit TestSink(bool fail_on_close) : fail_on_close_(fail_on_close)
        {
        }

        void on_frame_metadata(const plugins::ego::CapturedFrame&) override
        {
            ++frames;
        }

        void on_capture_status(const plugins::ego::CaptureStatus& status) override
        {
            last_status = status;
        }

        void close() override
        {
            closed = true;
            if (fail_on_close_)
                throw std::runtime_error(error());
        }

        std::string error() const override
        {
            return fail_on_close_ ? "metadata push failed" : "";
        }

        int frames = 0;
        plugins::ego::CaptureStatus last_status;
        bool closed = false;

    private:
        bool fail_on_close_;
    };

    std::vector<std::unique_ptr<plugins::ego::IMetadataSink>> children;
    auto schema = std::make_unique<TestSink>(true);
    auto status = std::make_unique<TestSink>(false);
    const auto* schema_observer = schema.get();
    const auto* status_observer = status.get();
    children.push_back(std::move(schema));
    children.push_back(std::move(status));
    const auto sink = plugins::ego::compose_metadata_sinks(std::move(children));

    sink->on_frame_metadata({});
    sink->on_capture_status({ plugins::ego::CaptureAvailability::Streaming, 42, {} });
    for (const auto* child : { schema_observer, status_observer })
    {
        CHECK(child->frames == 1);
        CHECK(child->last_status.availability == plugins::ego::CaptureAvailability::Streaming);
        CHECK(child->last_status.observed_at_ns == 42);
    }
    CHECK(sink->error() == "metadata push failed");
    CHECK_THROWS_MATCHES(sink->close(), std::runtime_error, Catch::Matchers::Message("metadata push failed"));
    CHECK(schema_observer->closed);
    CHECK(status_observer->closed);
}

TEST_CASE("EGO capture requires one configured stream for each eye", "[ego][writer][profile]")
{
    const TemporaryDirectory temp_dir;
    const auto stereo = stereo_outputs(temp_dir.path() / "left.mjpg");
    auto invalid = stereo;
    SECTION("missing eye")
    {
        invalid.pop_back();
    }
    SECTION("duplicate eye")
    {
        invalid.back().camera = invalid.front().camera;
    }

    const auto message = Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("stereo recording requires"));
    CHECK_THROWS_MATCHES(plugins::ego::FrameSink{ invalid }, std::invalid_argument, message);
    CHECK(std::filesystem::is_empty(temp_dir.path()));
    auto sink = std::make_unique<plugins::ego::FrameSink>(stereo);
    CHECK_THROWS_MATCHES((plugins::ego::EgoCamera{ {}, invalid, std::move(sink) }), std::invalid_argument, message);
}

TEST_CASE("EGO capture refuses existing sidecars before creating sibling outputs", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    const auto existing = temp_dir.path() / "ego_existing_sidecar_test";
    const auto sibling = temp_dir.path() / "ego_new_sidecar_test";
    {
        std::ofstream file(existing);
        file << "preserve";
    }
    const std::vector<plugins::ego::StreamConfig> streams{ { core::OrbbecEgoCameraStream_ColorLeft, sibling.string() },
                                                           { core::OrbbecEgoCameraStream_ColorRight, existing.string() } };
    SECTION("CloudXR factory")
    {
        REQUIRE_THROWS_AS(plugins::ego::create_frame_sink(streams, "ego"), std::invalid_argument);
    }
    SECTION("direct construction")
    {
        REQUIRE_THROWS_AS(plugins::ego::FrameSink{ streams }, std::invalid_argument);
    }
    CHECK(read_bytes(existing) == std::vector<uint8_t>{ 'p', 'r', 'e', 's', 'e', 'r', 'v', 'e' });
    CHECK_FALSE(std::filesystem::exists(sibling));
}

TEST_CASE("EGO capture rejects aliased outputs before creating files", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "ego_aliased_output_test";
    const std::vector<plugins::ego::StreamConfig> streams{
        { core::OrbbecEgoCameraStream_ColorLeft, output.string() },
        { core::OrbbecEgoCameraStream_ColorRight, (output.parent_path() / "." / output.filename()).string() }
    };
    SECTION("CloudXR factory")
    {
        REQUIRE_THROWS_AS(plugins::ego::create_frame_sink(streams, "ego"), std::invalid_argument);
    }
    SECTION("direct construction")
    {
        REQUIRE_THROWS_AS(plugins::ego::FrameSink{ streams }, std::invalid_argument);
    }
    CHECK_FALSE(std::filesystem::exists(output));
}

TEST_CASE("EGO FrameSink refuses a dangling output symlink", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "output.mjpg";
    const auto target = temp_dir.path() / "missing.mjpg";
    std::filesystem::create_symlink(target, output);
    const auto streams = stereo_outputs(output);

    REQUIRE_THROWS_AS(plugins::ego::FrameSink{ streams }, std::invalid_argument);
    CHECK(std::filesystem::read_symlink(output) == target);
    CHECK_FALSE(std::filesystem::exists(target));
}

TEST_CASE("EGO FrameSink cleans up empty sidecars if a later output fails to open", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    const auto first = temp_dir.path() / "first.mjpg";
    const std::vector<plugins::ego::StreamConfig> streams{ { core::OrbbecEgoCameraStream_ColorLeft, first.string() },
                                                           { core::OrbbecEgoCameraStream_ColorRight,
                                                             (first / "second.mjpg").string() } };

    REQUIRE_THROWS_AS(plugins::ego::FrameSink{ streams }, std::filesystem::filesystem_error);
    CHECK_FALSE(std::filesystem::exists(first));
}

TEST_CASE("EGO FrameSink gives one writer ownership of a contested output", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "contested.mjpg";
    const auto streams = stereo_outputs(output);
    std::barrier start(2);
    const auto attempt = [&](uint8_t marker)
    {
        start.arrive_and_wait();
        try
        {
            plugins::ego::FrameSink sink(streams);
            plugins::ego::CapturedFrame frame;
            frame.metadata.stream = streams.front().camera;
            frame.encoded_data = { 0xff, 0xd8, marker, 0xff, 0xd9 };
            sink.on_frame(frame);
            sink.close_media();
            return true;
        }
        catch (const std::invalid_argument&)
        {
            return false;
        }
    };

    auto first = std::async(std::launch::async, attempt, 0x01);
    const bool second_won = attempt(0x02);
    const bool first_won = first.get();
    REQUIRE(first_won != second_won);
    const uint8_t winner = first_won ? 0x01 : 0x02;
    CHECK(read_bytes(output) == std::vector<uint8_t>{ 0xff, 0xd8, winner, 0xff, 0xd9 });
}

TEST_CASE("EGO FrameSink rejects a frame from an unconfigured stream", "[ego][writer][metadata]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "left.mjpg";
    auto metadata = std::make_unique<RecordingMetadataSink>();
    auto* recorded = metadata.get();
    plugins::ego::FrameSink sink(stereo_outputs(output), std::move(metadata));
    plugins::ego::CapturedFrame frame;
    frame.metadata.stream = static_cast<core::OrbbecEgoCameraStream>(-1);
    frame.encoded_data = { 0xff, 0xd8, 0x01, 0xff, 0xd9 };
    bool accepted = false;

    REQUIRE_THROWS_MATCHES(
        sink.on_frame(frame, [&](const auto&) { accepted = true; }), std::invalid_argument,
        Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("unconfigured stream: -1")));
    CHECK_FALSE(accepted);
    CHECK(recorded->frames.empty());
    sink.close_media();
    CHECK(std::filesystem::file_size(output) == 0);
}

TEST_CASE("EGO FrameSink preserves H264 and H265 elementary stream bytes", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    for (const auto format : { core::OrbbecEgoPixelFormat_H264, core::OrbbecEgoPixelFormat_H265 })
    {
        const auto suffix = format == core::OrbbecEgoPixelFormat_H264 ? ".h264" : ".h265";
        const auto output = temp_dir.path() / (std::string("isaacteleop_ego") + suffix);
        size_t expected_size = 0;
        {
            plugins::ego::FrameSink sink(stereo_outputs(output, format));
            plugins::ego::CapturedFrame frame;
            frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
            frame.metadata.pixel_format = format;
            if (format == core::OrbbecEgoPixelFormat_H264)
                frame.encoded_data = { 0, 0, 0, 1, 0x67, 0x01, 0, 0, 0, 1, 0x68, 0x01, 0, 0, 0, 1, 0x65, 0x01 };
            else
                frame.encoded_data = { 0, 0, 0, 1, 0x40, 0x01, 0, 0, 0, 1, 0x42, 0x01,
                                       0, 0, 0, 1, 0x44, 0x01, 0, 0, 0, 1, 0x26, 0x01 };
            expected_size = frame.encoded_data.size();
            sink.on_frame(frame);
        }
        std::ifstream input(output, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        REQUIRE(bytes.size() == expected_size);
        CHECK(bytes[3] == 1);
    }
}

TEST_CASE("EGO stream validation delegates encoded FPS support to SDK profile selection", "[ego][profile]")
{
    plugins::ego::CaptureConfig capture;
    plugins::ego::StreamConfig h264{ core::OrbbecEgoCameraStream_ColorLeft, "unused.h264" };
    h264.pixel_format = core::OrbbecEgoPixelFormat_H264;
    h264.fps = 60;
    REQUIRE_NOTHROW(plugins::ego::validate_stream_config(h264, capture));

    plugins::ego::StreamConfig h265{ core::OrbbecEgoCameraStream_ColorRight, "unused.h265" };
    h265.pixel_format = core::OrbbecEgoPixelFormat_H265;
    capture.fps = 60;
    REQUIRE_NOTHROW(plugins::ego::validate_stream_config(h265, capture));

    capture.fps = 0;
    REQUIRE_NOTHROW(plugins::ego::validate_stream_config(h265, capture));
}

TEST_CASE("EGO resolved-profile certification closes automatic FPS bypass", "[ego][profile]")
{
    plugins::ego::StreamConfig stream{ core::OrbbecEgoCameraStream_ColorLeft, "unused.h264" };
    stream.pixel_format = core::OrbbecEgoPixelFormat_H264;
    stream.fps = 0;
    CHECK_NOTHROW(plugins::ego::validate_resolved_stream_config(stream, 30));
    CHECK_THROWS_MATCHES(
        plugins::ego::validate_resolved_stream_config(stream, 60), std::invalid_argument,
        Catch::Matchers::Message(
            "resolved encoded profile is 60 FPS, but this build certifies encoded recording only through 30 FPS; "
            "no profile fallback was attempted"));

    stream.pixel_format = core::OrbbecEgoPixelFormat_H265;
    CHECK_THROWS(plugins::ego::validate_resolved_stream_config(stream, 60));
    stream.pixel_format = core::OrbbecEgoPixelFormat_Mjpg;
    CHECK_NOTHROW(plugins::ego::validate_resolved_stream_config(stream, 60));
}

TEST_CASE("EGO FrameSink resumes compressed recording at an IDR after a sequence gap", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "isaacteleop_ego_gap.h264";
    const auto format = core::OrbbecEgoPixelFormat_H264;
    const std::vector<uint8_t> idr = { 0, 0, 0, 1, 0x67, 0x01, 0, 0, 0, 1, 0x68, 0x01, 0, 0, 0, 1, 0x65, 0x01 };
    const std::vector<uint8_t> p_frame = { 0, 0, 0, 1, 0x41, 0x01 };
    {
        plugins::ego::FrameSink sink(stereo_outputs(output, format));
        plugins::ego::CapturedFrame frame;
        frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
        frame.metadata.pixel_format = format;
        frame.metadata.sequence_number = 1;
        frame.encoded_data = idr;
        sink.on_frame(frame);

        frame.metadata.sequence_number = 3;
        frame.encoded_data = p_frame;
        sink.on_frame(frame);

        frame.metadata.sequence_number = 4;
        sink.on_frame(frame);

        frame.metadata.sequence_number = 5;
        frame.encoded_data = idr;
        sink.on_frame(frame);
    }
    std::ifstream input(output, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    REQUIRE(bytes.size() == idr.size() * 2);
}

TEST_CASE("EGO FrameSink starts every capture epoch at a parameterized IDR", "[ego][writer][reconnect]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "isaacteleop_ego_epoch.h264";
    const auto format = core::OrbbecEgoPixelFormat_H264;
    const auto idr = parameterized_idr(format);
    const std::vector<uint8_t> p_frame = { 0, 0, 0, 1, 0x41, 0x01 };
    {
        plugins::ego::FrameSink sink(stereo_outputs(output, format));
        plugins::ego::CapturedFrame frame;
        frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
        frame.metadata.pixel_format = format;
        frame.metadata.sequence_number = 100;
        frame.encoded_data = idr;
        sink.on_frame(frame);
        frame.metadata.sequence_number = 101;
        frame.encoded_data = p_frame;
        sink.on_frame(frame);

        sink.begin_capture_epoch();
        frame.metadata.sequence_number = 0;
        sink.on_frame(frame);
        frame.metadata.sequence_number = 1;
        frame.encoded_data = idr;
        sink.on_frame(frame);
    }
    auto expected = idr;
    expected.insert(expected.end(), p_frame.begin(), p_frame.end());
    expected.insert(expected.end(), idr.begin(), idr.end());
    REQUIRE(read_bytes(output) == expected);
}

TEST_CASE("EGO FrameSink removes legacy and firmware 1.1.1 timestamp SEI", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    for (const auto format : { core::OrbbecEgoPixelFormat_H264, core::OrbbecEgoPixelFormat_H265 })
    {
        const auto frame_field = format == core::OrbbecEgoPixelFormat_H264 ? "frameId" : "frame_seq";
        const std::vector<std::string> timestamp_payloads = {
            "ORBBEC,EGO_",
            "EGO0000000000_L,timestamp_us=1788430979164168," + std::string(frame_field) + "=1",
            "EGO0000000000_R,timestamp_us=1788430979180835," + std::string(frame_field) + "=2",
        };
        for (size_t index = 0; index < timestamp_payloads.size(); ++index)
        {
            const auto codec = format == core::OrbbecEgoPixelFormat_H264 ? "h264" : "h265";
            const auto output =
                temp_dir.path() / (std::string("isaacteleop_ego_timestamp_") + codec + "_" + std::to_string(index));
            const auto expected = parameterized_idr(format);
            auto encoded = expected;
            append_sei(encoded, format, timestamp_payloads[index]);
            if (format == core::OrbbecEgoPixelFormat_H265)
                append_sei(encoded, format, timestamp_payloads[index], true);

            {
                auto metadata_sink = std::make_unique<RecordingMetadataSink>();
                auto* metadata_sink_ptr = metadata_sink.get();
                plugins::ego::FrameSink sink(stereo_outputs(output, format), std::move(metadata_sink));
                plugins::ego::CapturedFrame frame;
                frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
                frame.metadata.pixel_format = format;
                frame.metadata.sequence_number = 1;
                frame.encoded_data = std::move(encoded);
                sink.on_frame(frame);
                REQUIRE(metadata_sink_ptr->frames.size() == 1);
                CHECK(metadata_sink_ptr->frames.front().encoded_data == expected);
                CHECK(metadata_sink_ptr->frames.front().metadata.encoded_bytes == expected.size());
            }

            REQUIRE(read_bytes(output) == expected);
        }
    }
}

TEST_CASE("EGO FrameSink preserves non-timestamp H264 and H265 SEI", "[ego][writer]")
{
    const TemporaryDirectory temp_dir;
    for (const auto format : { core::OrbbecEgoPixelFormat_H264, core::OrbbecEgoPixelFormat_H265 })
    {
        const auto frame_field = format == core::OrbbecEgoPixelFormat_H264 ? "frameId" : "frame_seq";
        const std::vector<std::string> ordinary_payloads = {
            "ORBBEC,CAMERA_INFO",
            "EGO0000000000_L,camera_info=stereo",
            "timestamp_us=1788430979164168," + std::string(frame_field) + "=1",
            "EGO0000000000_L," + std::string(frame_field) + "=1,timestamp_us=1788430979164168",
            "EGO0000000000_L,timestamp_us=1788430979164168," +
                std::string(format == core::OrbbecEgoPixelFormat_H264 ? "frame_seq" : "frameId") + "=1",
        };
        const auto codec = format == core::OrbbecEgoPixelFormat_H264 ? "h264" : "h265";
        const auto output = temp_dir.path() / (std::string("isaacteleop_ego_ordinary_sei_") + codec);
        auto encoded = parameterized_idr(format);
        for (const auto& payload : ordinary_payloads)
            append_sei(encoded, format, payload);
        if (format == core::OrbbecEgoPixelFormat_H265)
            append_sei(encoded, format, ordinary_payloads.front(), true);

        {
            auto metadata_sink = std::make_unique<RecordingMetadataSink>();
            auto* metadata_sink_ptr = metadata_sink.get();
            plugins::ego::FrameSink sink(stereo_outputs(output, format), std::move(metadata_sink));
            plugins::ego::CapturedFrame frame;
            frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
            frame.metadata.pixel_format = format;
            frame.metadata.sequence_number = 1;
            frame.encoded_data = encoded;
            sink.on_frame(frame);
            REQUIRE(metadata_sink_ptr->frames.size() == 1);
            CHECK(metadata_sink_ptr->frames.front().encoded_data == encoded);
        }

        REQUIRE(read_bytes(output) == encoded);
    }
}

TEST_CASE("EGO FrameSink observers share the canonical recording gate", "[ego][writer][preview]")
{
    const TemporaryDirectory temp_dir;
    for (const auto format : { core::OrbbecEgoPixelFormat_H264, core::OrbbecEgoPixelFormat_H265 })
    {
        const auto output =
            temp_dir.path() / (std::string("isaacteleop_ego_observer_") + std::to_string(static_cast<int>(format)));
        auto metadata = std::make_unique<RecordingMetadataSink>();
        auto* metadata_ptr = metadata.get();
        auto sink = std::make_unique<plugins::ego::FrameSink>(stereo_outputs(output, format), std::move(metadata));
        std::vector<plugins::ego::CapturedFrame> observed;
        const auto observe = [&](const plugins::ego::CapturedFrame& accepted)
        {
            REQUIRE(!metadata_ptr->frames.empty());
            CHECK(accepted.encoded_data == metadata_ptr->frames.back().encoded_data);
            CHECK(accepted.metadata.encoded_bytes == accepted.encoded_data.size());
            CHECK(accepted.sample_time_local_common_clock_ns == 100);
            CHECK(accepted.sample_time_raw_device_clock_ns == 200);
            observed.push_back(accepted);
        };
        std::vector<uint8_t> predicted;
        append_nal(predicted, format == core::OrbbecEgoPixelFormat_H264 ?
                                  std::initializer_list<uint8_t>{ 0x41, 0x01 } :
                                  std::initializer_list<uint8_t>{ 0x02, 0x01, 0x01 });
        auto canonical_idr = parameterized_idr(format);
        append_sei(canonical_idr, format, "ORBBEC,CAMERA_INFO");
        auto raw_idr = canonical_idr;
        append_sei(raw_idr, format, "ORBBEC,EGO_");
        std::vector<uint8_t> timestamp_only;
        append_sei(timestamp_only, format, "ORBBEC,EGO_");

        plugins::ego::CapturedFrame frame;
        frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
        frame.metadata.pixel_format = format;
        frame.metadata.capture_epoch = 7;
        frame.sample_time_local_common_clock_ns = 100;
        frame.sample_time_raw_device_clock_ns = 200;
        frame.encoded_data = predicted;
        sink->on_frame(frame, observe);
        CHECK(observed.empty());

        frame.metadata.sequence_number = 1;
        frame.encoded_data = raw_idr;
        sink->on_frame(frame, observe);
        REQUIRE(observed.size() == 1);
        CHECK(observed.back().encoded_data == canonical_idr);
        CHECK(frame.encoded_data == raw_idr);

        frame.metadata.sequence_number = 2;
        frame.encoded_data = timestamp_only;
        sink->on_frame(frame, observe);
        CHECK(observed.size() == 1);
        frame.metadata.sequence_number = 3;
        frame.encoded_data = predicted;
        sink->on_frame(frame, observe);
        REQUIRE(observed.size() == 2);
        CHECK(observed.back().encoded_data == predicted);

        frame.metadata.sequence_number = 5;
        sink->on_frame(frame, observe);
        frame.metadata.sequence_number = 6;
        sink->on_frame(frame, observe);
        CHECK(observed.size() == 2);
        frame.metadata.sequence_number = 7;
        frame.encoded_data = raw_idr;
        sink->on_frame(frame, observe);
        REQUIRE(observed.size() == 3);
        CHECK(observed.back().metadata.sequence_number == 7);

        sink->begin_capture_epoch();
        frame.metadata.capture_epoch = 8;
        frame.metadata.sequence_number = 0;
        frame.encoded_data = predicted;
        sink->on_frame(frame, observe);
        CHECK(observed.size() == 3);
        frame.metadata.sequence_number = 1;
        frame.encoded_data = raw_idr;
        sink->on_frame(frame, observe);
        REQUIRE(observed.size() == 4);
        CHECK(observed.back().metadata.capture_epoch == 8);
        CHECK(observed.back().encoded_data == canonical_idr);
        CHECK(metadata_ptr->frames.size() == observed.size());
        sink.reset();
    }
}

TEST_CASE("EGO FrameSink observers work when no metadata sink is supplied", "[ego][writer][preview]")
{
    const TemporaryDirectory temp_dir;
    const auto output = temp_dir.path() / "isaacteleop_ego_observer_no_metadata.mjpg";
    size_t observations = 0;
    {
        plugins::ego::FrameSink sink(stereo_outputs(output));
        plugins::ego::CapturedFrame frame;
        frame.metadata.stream = core::OrbbecEgoCameraStream_ColorLeft;
        frame.metadata.sequence_number = 42;
        frame.encoded_data = { 0xff, 0xd8, 0xff, 0xd9 };
        sink.on_frame(frame,
                      [&](const plugins::ego::CapturedFrame& accepted)
                      {
                          ++observations;
                          CHECK(accepted.metadata.sequence_number == 42);
                          CHECK(accepted.metadata.encoded_bytes == 4);
                          CHECK(accepted.encoded_data == frame.encoded_data);
                      });
        sink.close_metadata();
        CHECK(sink.metadata_error().empty());
    }
    CHECK(observations == 1);
}

TEST_CASE("EGO startup waits respond to cancellation without waiting for readiness timeout", "[ego][shutdown]")
{
    std::atomic<bool> cancelled{ false };
    std::mutex mutex;
    std::condition_variable wake;
    std::thread stopper(
        [&]
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            cancelled = true;
        });
    const auto start = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex);
    CHECK_THROWS_AS(plugins::ego::wait_capture_ready(
                        wake, lock, std::chrono::seconds(10), [] { return false; }, [&] { return cancelled.load(); }),
                    plugins::ego::CaptureCancelled);
    stopper.join();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
}

TEST_CASE("EGO startup wait reports cancellation even when the streams are ready", "[ego][shutdown]")
{
    std::mutex mutex;
    std::condition_variable wake;
    std::unique_lock<std::mutex> lock(mutex);
    CHECK_THROWS_AS(plugins::ego::wait_capture_ready(
                        wake, lock, std::chrono::seconds(10), [] { return true; }, [] { return true; }),
                    plugins::ego::CaptureCancelled);
}
