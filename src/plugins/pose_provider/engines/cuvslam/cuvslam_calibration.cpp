// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuvslam_calibration.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pose_provider
{
namespace
{

cuvslam::Distortion to_cuvslam(DistortionModel model, const std::vector<double>& c)
{
    using Model = cuvslam::Distortion::Model;
    switch (model)
    {
    case DistortionModel::None:
        return { Model::Pinhole, {} };
    case DistortionModel::RadTan5: // k1, k2, p1, p2, k3 -> Brown k1, k2, k3, p1, p2
        return { Model::Brown, { float(c[0]), float(c[1]), float(c[4]), float(c[2]), float(c[3]) } };
    case DistortionModel::Rational8: // Same order as cuVSLAM Polynomial.
        return { Model::Polynomial, std::vector<float>(c.begin(), c.end()) };
    default:
        throw std::invalid_argument("cuVSLAM has no exact equivalent of this distortion model");
    }
}

cuvslam::Pose to_cuvslam(const Transform& t)
{
    cuvslam::Pose pose;
    for (std::size_t i = 0; i < 4; ++i)
    {
        pose.rotation[i] = float(t.rotation_xyzw[i]);
    }
    for (std::size_t i = 0; i < 3; ++i)
    {
        pose.translation[i] = float(t.translation_m[i]);
    }
    return pose;
}

} // namespace

bool cuvslam_supports(DistortionModel model)
{
    return model == DistortionModel::None || model == DistortionModel::RadTan5 || model == DistortionModel::Rational8;
}

cuvslam::Rig make_cuvslam_rig(const ResolvedPoseSetup& setup)
{
    cuvslam::Rig rig;
    for (const StreamSetup& stream : setup.streams)
    {
        const CameraCalibration& c = stream.calibration;
        cuvslam::Camera camera{};
        camera.size = { int32_t(stream.layout.width), int32_t(stream.layout.height) };
        camera.principal = { float(c.cx), float(c.cy) };
        camera.focal = { float(c.fx), float(c.fy) };
        camera.rig_from_camera = to_cuvslam(c.T_body_camera);
        camera.distortion = to_cuvslam(c.distortion, c.coefficients);
        rig.cameras.push_back(std::move(camera));
    }
    return rig;
}

Transform from_cuvslam(const cuvslam::Pose& pose)
{
    Transform t;
    for (std::size_t i = 0; i < 4; ++i)
    {
        t.rotation_xyzw[i] = pose.rotation[i];
    }
    for (std::size_t i = 0; i < 3; ++i)
    {
        t.translation_m[i] = pose.translation[i];
    }
    return t;
}

} // namespace pose_provider
