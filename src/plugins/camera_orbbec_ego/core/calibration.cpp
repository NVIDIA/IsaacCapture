// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device.hpp"

#include <glm/gtc/quaternion.hpp>

#include <array>
#include <cmath>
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

std::optional<Pose> pose(const YAML::Node& rows, const YAML::Node& translation, bool invert)
{
    // The IMU file gives T_cam_imu. The stereo file gives T_right_left, in the opposite direction.
    glm::dmat3 rotation{};
    glm::dvec3 offset{};
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col)
            rotation[col][row] = rows[row][col].as<double>();
        offset[row] = (invert ? translation[row] : rows[row][3]).as<double>() * 0.001;
        if (!std::isfinite(offset[row]))
            return {};
    }
    constexpr double tolerance = 1e-4;
    if (!(std::abs(glm::determinant(rotation) - 1.0) < tolerance))
        return {};
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j)
            if (std::abs(glm::dot(rotation[i], rotation[j]) - (i == j ? 1.0 : 0.0)) > tolerance)
                return {};
    if (invert)
    {
        rotation = glm::transpose(rotation);
        offset = -(rotation * offset);
    }
    const auto q = glm::normalize(glm::quat_cast(rotation));
    return Pose{ { offset.x, offset.y, offset.z }, { q.x, q.y, q.z, q.w } };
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
            const auto imu = YAML::Load(device_calibration(device, OB_RAW_DATA_IMU_CALIB_YAML));
            group.imu->pose = pose(imu["cam0"]["T_cam_imu"], {}, false);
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
