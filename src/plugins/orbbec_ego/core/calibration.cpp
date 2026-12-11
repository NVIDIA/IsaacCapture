// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "calibration.hpp"

#include "raw_calibration.hpp"

#include <glm/gtc/quaternion.hpp>

#include <yaml-cpp/yaml.h>

// Separate std headers because clang-format's module category does not match yaml-cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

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

struct Transform
{
    glm::dmat3 rotation{ 1.0 };
    glm::dvec3 translation{}; // millimeters in the SDK and device YAML

    void set_rotation_row(size_t row, const auto& values)
    {
        for (size_t column = 0; column < 3; ++column)
            rotation[column][row] = values[column];
    }
};

const char* rotation_error(const glm::dmat3& rotation)
{
    constexpr double tolerance = 1e-4;
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j)
            if (!(std::abs(glm::dot(rotation[i], rotation[j]) - (i == j ? 1.0 : 0.0)) <= tolerance))
                return "rotation must be orthonormal";
    return std::abs(glm::determinant(rotation) - 1.0) <= tolerance ? nullptr : "rotation determinant must be +1";
}

std::shared_ptr<core::OrbbecEgoExtrinsicsT> make_extrinsics(const Transform& transform,
                                                            core::OrbbecEgoCalibrationSource source)
{
    const auto q = glm::normalize(glm::quat_cast(transform.rotation));
    const auto meters = transform.translation * 0.001;
    auto result = std::make_shared<core::OrbbecEgoExtrinsicsT>();
    result->pose =
        std::make_shared<core::Pose>(core::Point(meters.x, meters.y, meters.z), core::Quaternion(q.x, q.y, q.z, q.w));
    result->source = source;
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
    result->model = core::OrbbecEgoDistortionModel_KannalaBrandt4;
    result->source = core::OrbbecEgoCalibrationSource_AlignmentYaml;
    const auto distortion = yaml_field(node, "distortion", path);
    const auto distortion_path = path + ".distortion";
    const auto coefficient = [&](const char* name, bool required = false)
    {
        const auto field = yaml_field(distortion, name, distortion_path, required);
        const auto field_path = distortion_path + "." + name;
        return field.IsDefined() ? checked_float(yaml_value<double>(field, field_path), field_path) : 0.0f;
    };
    result->coefficients = std::make_shared<core::OrbbecEgoDistortionCoefficients>(
        coefficient("k1", true), coefficient("k2", true), coefficient("k3", true), coefficient("k4", true),
        coefficient("k5"), coefficient("k6"), coefficient("p1"), coefficient("p2"));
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
        result.set_rotation_row(row, yaml_row<3>(rotation[row], rotation_path + "[" + std::to_string(row) + "]"));
    if (const auto* error = rotation_error(result.rotation))
        throw CalibrationYamlError(rotation_path + ": " + error);
    const auto t = yaml_row<3>(yaml_field(node, "translation", extrinsics_path), extrinsics_path + ".translation");
    result.translation = { t[0], t[1], t[2] };
    return result;
}

Transform relative_transform(const Transform& left, const Transform& right)
{
    // Both YAML poses are relative to a shared reference; compose right * inverse(left).
    const auto rotation = right.rotation * glm::transpose(left.rotation);
    return { rotation, right.translation - rotation * left.translation };
}

} // namespace

std::shared_ptr<core::OrbbecEgoCameraIntrinsicsT> sdk_intrinsics(const OBCalibrationParam& param, OBSensorType sensor)
{
    const auto& source = param.intrinsics[sensor];
    const auto& distortion = param.distortion[sensor];
    if (source.width <= 0 || source.height <= 0 || source.fx <= 0 || source.fy <= 0)
        return {};
    for (const float v : { source.fx, source.fy, source.cx, source.cy, distortion.k1, distortion.k2, distortion.k3,
                           distortion.k4, distortion.k5, distortion.k6, distortion.p1, distortion.p2 })
        if (!std::isfinite(v))
            return {};
    auto result = std::make_shared<core::OrbbecEgoCameraIntrinsicsT>();
    result->width = source.width;
    result->height = source.height;
    result->fx = source.fx;
    result->fy = source.fy;
    result->cx = source.cx;
    result->cy = source.cy;
    switch (distortion.model)
    {
    case OB_DISTORTION_NONE:
        result->model = core::OrbbecEgoDistortionModel_NoDistortion;
        break;
    case OB_DISTORTION_MODIFIED_BROWN_CONRADY:
        result->model = core::OrbbecEgoDistortionModel_ModifiedBrownConrady;
        break;
    case OB_DISTORTION_INVERSE_BROWN_CONRADY:
        result->model = core::OrbbecEgoDistortionModel_InverseBrownConrady;
        break;
    case OB_DISTORTION_BROWN_CONRADY:
        result->model = core::OrbbecEgoDistortionModel_BrownConrady;
        break;
    case OB_DISTORTION_BROWN_CONRADY_K6:
        result->model = core::OrbbecEgoDistortionModel_BrownConradyK6;
        break;
    case OB_DISTORTION_KANNALA_BRANDT4:
        result->model = core::OrbbecEgoDistortionModel_KannalaBrandt4;
        break;
    default:
        return {};
    }
    result->source = core::OrbbecEgoCalibrationSource_Sdk;
    result->coefficients = std::make_shared<core::OrbbecEgoDistortionCoefficients>(
        distortion.k1, distortion.k2, distortion.k3, distortion.k4, distortion.k5, distortion.k6, distortion.p1,
        distortion.p2);
    return result;
}

std::shared_ptr<core::OrbbecEgoExtrinsicsT> sdk_extrinsics(const OBExtrinsic& extrinsic)
{
    Transform transform;
    for (size_t row = 0; row < 3; ++row)
        transform.set_rotation_row(row, &extrinsic.rot[row * 3]);
    if (rotation_error(transform.rotation) ||
        !std::ranges::all_of(extrinsic.trans, [](float t) { return std::isfinite(t); }))
        return {};
    transform.translation = { extrinsic.trans[0], extrinsic.trans[1], extrinsic.trans[2] };
    return make_extrinsics(transform, core::OrbbecEgoCalibrationSource_Sdk);
}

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
        parsed.set_rotation_row(row, values);
        parsed.translation[row] = values[3];
    }
    const auto bottom = yaml_row<4>(transform[3], path + "[3]");
    for (size_t column = 0; column < 4; ++column)
    {
        if (std::abs(bottom[column] - (column == 3 ? 1.0 : 0.0)) > 1e-6)
            throw CalibrationYamlError(path + "[3]: expected homogeneous row [0, 0, 0, 1]");
    }
    if (const auto* error = rotation_error(parsed.rotation))
        throw CalibrationYamlError(path + ": " + error);
    // The SDK registers cam0.T_cam_imu as accel -> left, with the gyro coincident.
    auto accel = calibration.accel_to_left ? calibration.accel_to_left :
                                             make_extrinsics(parsed, core::OrbbecEgoCalibrationSource_ImuYaml);
    auto gyro = calibration.gyro_to_left ? calibration.gyro_to_left :
                                           make_extrinsics(parsed, core::OrbbecEgoCalibrationSource_ImuYaml);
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
                left_to_right = make_extrinsics(relative_transform(*left_transform, *right_transform),
                                                core::OrbbecEgoCalibrationSource_AlignmentYaml);
            else
            {
                const auto info = yaml_field(document, "calibration_info", "alignment", false);
                const auto reference = info.IsDefined() ?
                                           yaml_field(info, "reference_camera", "calibration_info", false) :
                                           YAML::Node(YAML::NodeType::Undefined);
                // The nominal left reference has an identity pose when its pose is omitted.
                if (!reference.IsDefined() ||
                    yaml_value<std::string>(reference, "calibration_info.reference_camera") == "cam_0")
                    left_to_right = make_extrinsics(*right_transform, core::OrbbecEgoCalibrationSource_AlignmentYaml);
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
