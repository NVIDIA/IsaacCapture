// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

#include <yaml-cpp/yaml.h>

namespace plugins::camera_orbbec_ego
{
namespace
{
using core::camera::DistortionModel;
using core::camera::Intrinsics;
using core::camera::Pose;

// The SDK stream profile can lack the calibration stored in the camera's flash.
std::string device_calibration(const ob::Device& device, OBPropertyID property)
{
    std::string data;
    bool complete = false;
    bool failed = false;
    std::size_t total = 0;
    device.getRawData(property,
                      [&](OBDataTranState state, OBDataChunk* chunk) noexcept
                      {
                          if (state == DATA_TRAN_STAT_DONE && !complete)
                          {
                              complete = true;
                              return;
                          }
                          if (state != DATA_TRAN_STAT_TRANSFERRING || !chunk || !chunk->data || complete ||
                              chunk->offset != data.size() || chunk->offset > chunk->fullDataSize ||
                              chunk->size > chunk->fullDataSize - chunk->offset ||
                              (total && total != chunk->fullDataSize))
                          {
                              failed = true;
                              return;
                          }
                          total = chunk->fullDataSize;
                          try
                          {
                              data.append(reinterpret_cast<const char*>(chunk->data), chunk->size);
                          }
                          catch (...)
                          {
                              failed = true;
                          }
                      });
    if (failed || !complete || data.empty() || data.size() != total)
        throw std::runtime_error("incomplete EGO calibration transfer");
    if (data.starts_with("%YAML:1.0"))
        data.erase(0, 9); // OpenCV's non-standard version directive
    return data;
}

using Rotation = std::array<std::array<double, 3>, 3>;

std::array<double, 4> quaternion(const Rotation& r)
{
    // Each term is four times the squared component minus one. Start with the
    // largest to avoid a small divisor, preferring w, x, y, z in a tie.
    const double trace = r[0][0] + r[1][1] + r[2][2];
    const double x_term = r[0][0] - r[1][1] - r[2][2];
    const double y_term = r[1][1] - r[0][0] - r[2][2];
    const double z_term = r[2][2] - r[0][0] - r[1][1];
    const double largest = std::max({ trace, x_term, y_term, z_term });
    const double component = 0.5 * std::sqrt(1.0 + largest);
    const double scale = 0.25 / component;
    std::array<double, 4> q;
    if (largest == trace)
        q = { (r[2][1] - r[1][2]) * scale, (r[0][2] - r[2][0]) * scale, (r[1][0] - r[0][1]) * scale, component };
    else if (largest == x_term)
        q = { component, (r[0][1] + r[1][0]) * scale, (r[0][2] + r[2][0]) * scale, (r[2][1] - r[1][2]) * scale };
    else if (largest == y_term)
        q = { (r[0][1] + r[1][0]) * scale, component, (r[1][2] + r[2][1]) * scale, (r[0][2] - r[2][0]) * scale };
    else
        q = { (r[0][2] + r[2][0]) * scale, (r[1][2] + r[2][1]) * scale, component, (r[1][0] - r[0][1]) * scale };

    const auto& [x, y, z, w] = q;
    const double inverse_length = 1.0 / std::sqrt((w * w + x * x) + (y * y + z * z));
    return { x * inverse_length, y * inverse_length, z * inverse_length, w * inverse_length };
}

std::optional<Pose> pose(const YAML::Node& rows, const YAML::Node& translation, bool invert)
{
    // EGO stores translations in millimetres in both align_calib.yaml and
    // imu_calib.yaml. Isaac Capture expects positions in metres.
    Rotation r{};
    std::array<double, 3> offset{};
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t col = 0; col < 3; ++col)
            r[row][col] = rows[row][col].as<double>();
        offset[row] = (invert ? translation[row] : rows[row][3]).as<double>() * 0.001;
        if (!std::isfinite(offset[row]))
            return {};
    }
    constexpr double tolerance = 1e-4;
    const double determinant = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) -
                               r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
                               r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if (!(std::abs(determinant - 1.0) < tolerance))
        return {};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = i; j < 3; ++j)
        {
            const double dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            if (std::abs(dot - (i == j ? 1.0 : 0.0)) > tolerance)
                return {};
        }
    if (invert)
    {
        std::swap(r[0][1], r[1][0]);
        std::swap(r[0][2], r[2][0]);
        std::swap(r[1][2], r[2][1]);
        const auto [x, y, z] = offset;
        for (std::size_t i = 0; i < 3; ++i)
            offset[i] = -(r[i][0] * x + r[i][1] * y + r[i][2] * z);
    }
    return Pose{ offset, quaternion(r) };
}

Intrinsics intrinsics(const YAML::Node& camera, const core::camera::StreamDescription& stream)
{
    const auto width = camera["image_width"].as<unsigned>();
    const auto height = camera["image_height"].as<unsigned>();
    // Orbbec's DCD111-311_convert_config.json removes 50 rows at the top and bottom without scaling.
    const bool cropped = width == 1600 && height == 1300 && stream.width == 1600 && stream.height == 1200;
    if (!cropped && (width != stream.width || height != stream.height))
        throw std::runtime_error("no device intrinsics at " + std::to_string(stream.width) + "x" +
                                 std::to_string(stream.height));
    if (camera["distortion_model"].as<std::string>() != "KB")
        throw std::runtime_error("expected KB distortion model");

    const auto lens = camera["intrinsics"];
    const auto d = camera["distortion"];
    Intrinsics result{ lens["fx"].as<double>(),
                       lens["fy"].as<double>(),
                       lens["cx"].as<double>(),
                       lens["cy"].as<double>(),
                       DistortionModel::FISHEYE,
                       { d["k1"].as<double>(), d["k2"].as<double>(), d["k3"].as<double>(), d["k4"].as<double>() } };
    if (cropped)
        result.cy -= 50.0;
    if (const auto reason = core::camera::problem_with(result); !reason.empty())
        throw std::runtime_error(reason);
    return result;
}
} // namespace

void read_profile_intrinsics(const ob::VideoStreamProfile& profile, core::camera::StreamDescription& stream)
{
    try
    {
        const auto lens = profile.getIntrinsic();
        const auto d = profile.getDistortion();
        if (!std::cmp_equal(lens.width, stream.width) || !std::cmp_equal(lens.height, stream.height) ||
            d.model != OB_DISTORTION_KANNALA_BRANDT4)
            return;
        Intrinsics result{ lens.fx, lens.fy, lens.cx, lens.cy, DistortionModel::FISHEYE, { d.k1, d.k2, d.k3, d.k4 } };
        if (core::camera::problem_with(result).empty())
            stream.intrinsics = std::move(result);
    }
    catch (const ob::Error&)
    {
        // Without conversion parameters the SDK throws here, even when flash has valid calibration.
    }
}

std::vector<std::string> parse_stereo_calibration(const std::string& yaml, core::camera::GroupDescription& group)
{
    const auto document = YAML::Load(yaml);
    std::array<YAML::Node, 2> eyes;
    std::array<std::size_t, 2> counts{};
    for (const auto& camera : document["cameras"])
    {
        if (!camera.IsMap())
            continue;
        const auto id = camera["id"].as<std::string>("");
        if (id != "cam_0" && id != "cam_1")
            continue;
        const std::size_t eye = id == "cam_0" ? 0 : 1;
        if (++counts[eye] == 1)
            eyes[eye].reset(camera);
    }

    // Each lens and the baseline are independent, even when one field fails YAML conversion.
    std::vector<std::string> warnings;
    for (std::size_t i = 0; i < eyes.size(); ++i)
    {
        auto& stream = group.streams.at(i);
        if (counts[i] > 1)
        {
            warnings.push_back(stream.id + ": duplicate calibration id 'cam_" + std::to_string(i) + "'");
            continue;
        }
        if (stream.intrinsics)
            continue;
        try
        {
            stream.intrinsics = intrinsics(eyes[i], stream);
        }
        catch (const std::exception& error)
        {
            warnings.push_back(stream.id + " intrinsics: " + error.what());
        }
    }
    auto& right = group.streams[1];
    if (counts[1] > 1)
    {
        right.pose.reset();
        return warnings;
    }
    try
    {
        if (document["calibration_info"]["reference_camera"].as<std::string>() != "cam_0")
            throw std::runtime_error("expected cam_0 as reference_camera");
        const auto transform = eyes[1]["extrinsics"];
        // The stereo extrinsics map left to right. Invert them to express
        // the right camera's pose in the left optical frame.
        right.pose = pose(transform["rotation"], transform["translation"], true);
        if (!right.pose)
            warnings.push_back("invalid device pose for " + right.id);
    }
    catch (const std::exception& error)
    {
        right.pose.reset();
        warnings.push_back(right.id + " pose: " + error.what());
    }
    return warnings;
}

std::optional<core::camera::Pose> parse_imu_calibration(const std::string& yaml)
{
    const auto imu = YAML::Load(yaml);
    const auto transform = imu["cam0"]["T_cam_imu"];
    if (!transform.IsSequence() || (transform.size() != 3 && transform.size() != 4))
        return {};
    for (const auto& row : transform)
        if (!row.IsSequence() || row.size() != 4)
            return {};
    if (transform.size() == 4)
    {
        constexpr std::array expected{ 0.0, 0.0, 0.0, 1.0 };
        for (std::size_t col = 0; col < expected.size(); ++col)
            if (transform[3][col].as<double>() != expected[col])
                return {};
    }

    // T_cam_imu already maps IMU coordinates into the left optical frame.
    return pose(transform, {}, false);
}

std::vector<std::string> read_calibration(const ob::Device& device, core::camera::GroupDescription& group)
{
    std::vector<std::string> warnings;
    group.streams[0].pose = Pose{}; // The reference frame is the left optical frame.
    try
    {
        warnings = parse_stereo_calibration(device_calibration(device, OB_RAW_DATA_ALIGN_CALIB_YAML), group);
    }
    catch (const std::exception& error)
    {
        warnings.push_back(std::string("stereo calibration: ") + error.what());
    }
    if (group.imu)
    {
        try
        {
            group.imu->pose = parse_imu_calibration(device_calibration(device, OB_RAW_DATA_IMU_CALIB_YAML));
            if (!group.imu->pose)
                warnings.emplace_back("invalid device IMU pose");
        }
        catch (const std::exception& error)
        {
            warnings.push_back(std::string("IMU calibration: ") + error.what());
        }
    }
    return warnings;
}
} // namespace plugins::camera_orbbec_ego
