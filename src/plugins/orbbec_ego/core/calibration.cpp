// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "calibration.hpp"

#include "raw_calibration.hpp"

#include <yaml-cpp/yaml.h>

// Separate std headers because clang-format's module category does not match yaml-cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace plugins::ego
{

namespace
{

YAML::Node read_yaml_document(const std::string& yaml)
{
    std::string input = yaml;
    // The IMU file uses OpenCV's version directive.
    if (input.rfind("%YAML:1.0", 0) == 0)
        input.replace(0, 9, "%YAML 1.1");
    try
    {
        const auto documents = YAML::LoadAll(input);
        if (documents.size() != 1)
            throw CalibrationYamlError("expected exactly one YAML document");
        return documents.front();
    }
    catch (const YAML::Exception& error)
    {
        throw CalibrationYamlError(error.what());
    }
}

YAML::Node yaml_field(const YAML::Node& mapping, const std::string& name, const std::string& path, bool required = true)
{
    if (!mapping.IsMap())
        throw CalibrationYamlError(path + ": expected a mapping");
    YAML::Node result(YAML::NodeType::Undefined);
    for (const auto& field : mapping)
    {
        if (!field.first.IsScalar() || field.first.Scalar() != name)
            continue;
        if (result.IsDefined())
            throw CalibrationYamlError(path + "." + name + ": duplicate field");
        result = field.second;
    }
    if (required && !result.IsDefined())
        throw CalibrationYamlError(path + "." + name + ": missing field");
    return result;
}

template <typename T>
T yaml_value(const YAML::Node& node, const std::string& path)
{
    try
    {
        return node.as<T>();
    }
    catch (const YAML::Exception& error)
    {
        throw CalibrationYamlError(path + ": " + error.what());
    }
}

float checked_float(double value, const std::string& path)
{
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw CalibrationYamlError(path + ": expected a finite number representable as float");
    return static_cast<float>(value);
}

template <size_t N>
std::array<double, N> yaml_row(const YAML::Node& sequence, const std::string& path)
{
    if (!sequence.IsSequence() || sequence.size() != N)
        throw CalibrationYamlError(path + ": expected " + std::to_string(N) + " values");
    std::array<double, N> row{};
    for (size_t index = 0; index < N; ++index)
    {
        const auto element = path + "[" + std::to_string(index) + "]";
        row[index] = yaml_value<double>(sequence[index], element);
        checked_float(row[index], element);
    }
    return row;
}

using Rotation = std::array<std::array<double, 3>, 3>;

struct Transform
{
    Rotation rotation{};
    std::array<double, 3> translation{};
};

void validate_rotation(const Rotation& rotation, const std::string& path)
{
    constexpr double tolerance = 1e-4;
    for (size_t first = 0; first < 3; ++first)
    {
        for (size_t second = 0; second < 3; ++second)
        {
            double product = 0;
            for (size_t row = 0; row < 3; ++row)
                product += rotation[row][first] * rotation[row][second];
            if (std::abs(product - (first == second ? 1.0 : 0.0)) > tolerance)
                throw CalibrationYamlError(path + ": rotation must be orthonormal");
        }
    }
    const auto& [a, b, c] = rotation;
    const double determinant =
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
    if (std::abs(determinant - 1.0) > tolerance)
        throw CalibrationYamlError(path + ": rotation determinant must be +1");
}

std::shared_ptr<core::OrbbecEgoExtrinsicsT> make_extrinsics(const Transform& transform, const std::string& path)
{
    auto result = std::make_shared<core::OrbbecEgoExtrinsicsT>();
    for (const auto& row : transform.rotation)
    {
        for (double item : row)
            result->rotation.push_back(static_cast<float>(item));
    }
    for (double item : transform.translation)
        result->translation_mm.push_back(checked_float(item, path + ".translation"));
    return result;
}

std::shared_ptr<core::OrbbecEgoCameraIntrinsicsT> read_intrinsics(const YAML::Node& node, const std::string& path)
{
    auto result = std::make_shared<core::OrbbecEgoCameraIntrinsicsT>();
    for (auto [name, dimension] :
         { std::pair{ "image_width", &result->width }, std::pair{ "image_height", &result->height } })
    {
        const auto field_path = path + "." + name;
        *dimension = yaml_value<uint32_t>(yaml_field(node, name, path), field_path);
        if (*dimension == 0)
            throw CalibrationYamlError(field_path + ": expected a positive dimension");
    }
    const auto intrinsics = yaml_field(node, "intrinsics", path);
    const auto intrinsics_path = path + ".intrinsics";
    for (auto [name, value] : { std::pair{ "fx", &result->fx }, std::pair{ "fy", &result->fy },
                                std::pair{ "cx", &result->cx }, std::pair{ "cy", &result->cy } })
    {
        const auto field_path = intrinsics_path + "." + name;
        *value = checked_float(yaml_value<double>(yaml_field(intrinsics, name, intrinsics_path), field_path), field_path);
    }
    if (result->fx <= 0 || result->fy <= 0)
        throw CalibrationYamlError(intrinsics_path + ": fx and fy must be positive");

    const auto model_path = path + ".distortion_model";
    const auto model = yaml_value<std::string>(yaml_field(node, "distortion_model", path), model_path);
    if (model != "KB")
        throw CalibrationYamlError(model_path + ": unsupported model '" + model + "'");
    result->distortion_model = OB_DISTORTION_KANNALA_BRANDT4;
    const auto distortion = yaml_field(node, "distortion", path);
    const auto distortion_path = path + ".distortion";
    constexpr std::array coefficients{ "k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2" };
    for (size_t i = 0; i < coefficients.size(); ++i)
    {
        const auto* name = coefficients[i];
        const auto field_path = distortion_path + "." + name;
        // KB needs four coefficients; unused slots follow the SDK's vector order.
        const auto coefficient = yaml_field(distortion, name, distortion_path, i < 4);
        result->distortion.push_back(
            coefficient.IsDefined() ? checked_float(yaml_value<double>(coefficient, field_path), field_path) : 0.0f);
    }
    return result;
}

std::optional<Transform> read_extrinsics(const YAML::Node& camera, const std::string& path)
{
    const auto node = yaml_field(camera, "extrinsics", path, false);
    if (!node.IsDefined())
        return std::nullopt;
    const auto extrinsics_path = path + ".extrinsics";
    const auto rotation = yaml_field(node, "rotation", extrinsics_path);
    const auto rotation_path = extrinsics_path + ".rotation";
    if (!rotation.IsSequence() || rotation.size() != 3)
        throw CalibrationYamlError(rotation_path + ": expected 3 rows");
    Transform result;
    for (size_t row = 0; row < 3; ++row)
        result.rotation[row] = yaml_row<3>(rotation[row], rotation_path + "[" + std::to_string(row) + "]");
    validate_rotation(result.rotation, rotation_path);
    result.translation = yaml_row<3>(yaml_field(node, "translation", extrinsics_path), extrinsics_path + ".translation");
    return result;
}

Transform relative_transform(const Transform& left, const Transform& right)
{
    // Both YAML poses are relative to a shared reference; compose right * inverse(left).
    Transform relative;
    for (size_t row = 0; row < 3; ++row)
    {
        relative.translation[row] = right.translation[row];
        for (size_t column = 0; column < 3; ++column)
        {
            for (size_t i = 0; i < 3; ++i)
                relative.rotation[row][column] += right.rotation[row][i] * left.rotation[column][i];
            relative.translation[row] -= relative.rotation[row][column] * left.translation[column];
        }
    }
    return relative;
}

} // namespace

void populate_imu_calibration_from_yaml(const std::string& yaml, core::OrbbecEgoCalibrationT& calibration)
{
    const auto document = read_yaml_document(yaml);
    const auto camera = yaml_field(document, "cam0", "IMU");
    const auto transform = yaml_field(camera, "T_cam_imu", "cam0");
    const std::string path = "cam0.T_cam_imu";
    if (!transform.IsSequence() || transform.size() != 4)
        throw CalibrationYamlError(path + ": expected 4 rows");
    Transform parsed;
    for (size_t row = 0; row < 3; ++row)
    {
        const auto values = yaml_row<4>(transform[row], path + "[" + std::to_string(row) + "]");
        std::copy_n(values.begin(), 3, parsed.rotation[row].begin());
        parsed.translation[row] = values[3];
    }
    const auto bottom = yaml_row<4>(transform[3], path + "[3]");
    for (size_t column = 0; column < 4; ++column)
    {
        if (std::abs(bottom[column] - (column == 3 ? 1.0 : 0.0)) > 1e-6)
            throw CalibrationYamlError(path + "[3]: expected homogeneous row [0, 0, 0, 1]");
    }
    validate_rotation(parsed.rotation, path);
    // The SDK registers cam0.T_cam_imu as accel -> left, with the gyro coincident.
    auto accel = calibration.accel_to_left ? calibration.accel_to_left : make_extrinsics(parsed, path);
    auto gyro = calibration.gyro_to_left ? calibration.gyro_to_left : make_extrinsics(parsed, path);
    calibration.accel_to_left = std::move(accel);
    calibration.gyro_to_left = std::move(gyro);
}

void populate_stereo_calibration_from_yaml(const std::string& yaml, core::OrbbecEgoCalibrationT& calibration)
{
    const auto document = read_yaml_document(yaml);
    const auto cameras = yaml_field(document, "cameras", "alignment");
    if (!cameras.IsSequence())
        throw CalibrationYamlError("cameras: expected a sequence");
    YAML::Node left(YAML::NodeType::Undefined);
    YAML::Node right(YAML::NodeType::Undefined);
    for (size_t index = 0; index < cameras.size(); ++index)
    {
        const auto camera = cameras[index];
        const auto path = "cameras[" + std::to_string(index) + "]";
        const auto id = yaml_value<std::string>(yaml_field(camera, "id", path), path + ".id");
        if (id != "cam_0" && id != "cam_1")
            continue;
        auto& entry = id == "cam_0" ? left : right;
        if (entry.IsDefined())
            throw CalibrationYamlError("cameras: duplicate id '" + id + "'");
        entry = camera;
    }
    if (!left.IsDefined() || !right.IsDefined())
        throw CalibrationYamlError(!left.IsDefined() ? "cameras: missing id 'cam_0'" : "cameras: missing id 'cam_1'");

    auto left_intrinsics = calibration.color_left ? calibration.color_left : read_intrinsics(left, "cameras.cam_0");
    auto right_intrinsics = calibration.color_right ? calibration.color_right : read_intrinsics(right, "cameras.cam_1");
    auto left_to_right = calibration.left_to_right;
    if (!left_to_right)
    {
        const auto right_transform = read_extrinsics(right, "cameras.cam_1");
        if (right_transform)
        {
            const auto left_transform = read_extrinsics(left, "cameras.cam_0");
            if (left_transform)
                left_to_right = make_extrinsics(relative_transform(*left_transform, *right_transform), "left_to_right");
            else
            {
                const auto info = yaml_field(document, "calibration_info", "alignment", false);
                const auto reference = info.IsDefined() ?
                                           yaml_field(info, "reference_camera", "calibration_info", false) :
                                           YAML::Node(YAML::NodeType::Undefined);
                // The nominal left reference has an identity pose when its pose is omitted.
                if (!reference.IsDefined() ||
                    yaml_value<std::string>(reference, "calibration_info.reference_camera") == "cam_0")
                    left_to_right = make_extrinsics(*right_transform, "left_to_right");
            }
        }
    }
    calibration.color_left = std::move(left_intrinsics);
    calibration.color_right = std::move(right_intrinsics);
    calibration.left_to_right = std::move(left_to_right);
}

void detail::RawCalibrationTransfer::append(size_t total_size, size_t offset, const uint8_t* data, size_t size) noexcept
{
    if (failed_)
        return;
    // The SDK delivers contiguous chunks. Reject gaps and overlaps before copying.
    if (completed_ || !data || !size || !total_size || offset > total_size || size > total_size - offset ||
        offset != data_.size() || (total_size_ && total_size_ != total_size))
    {
        fail();
        return;
    }
    total_size_ = total_size;
    try
    {
        // Allocate only received bytes, not the device's untrusted total length.
        data_.append(reinterpret_cast<const char*>(data), size);
    }
    catch (...)
    {
        exception_ = std::current_exception();
        fail();
    }
}

void detail::RawCalibrationTransfer::complete() noexcept
{
    if (completed_)
        fail();
    completed_ = true;
}

void detail::RawCalibrationTransfer::fail() noexcept
{
    failed_ = true;
}

std::string detail::RawCalibrationTransfer::finish() const
{
    if (exception_)
        std::rethrow_exception(exception_);
    if (failed_ || !completed_ || !total_size_ || data_.size() != total_size_)
        throw std::runtime_error("Ego raw calibration transfer failed");
    return data_;
}

std::string raw_data(const std::shared_ptr<ob::Device>& device, OBPropertyID id)
{
    detail::RawCalibrationTransfer transfer;
    device->getRawData(id,
                       [&transfer](OBDataTranState state, OBDataChunk* chunk) noexcept
                       {
                           if (state == DATA_TRAN_STAT_TRANSFERRING && chunk)
                               transfer.append(chunk->fullDataSize, chunk->offset, chunk->data, chunk->size);
                           // DONE carries no payload, so handle it independently of chunk data.
                           else if (state == DATA_TRAN_STAT_DONE)
                               transfer.complete();
                           else
                               transfer.fail();
                       });
    return transfer.finish();
}

} // namespace plugins::ego
