// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Canonical calibration to cuVSLAM types. The cuVSLAM rig frame is Body, so world_from_rig is Body's pose in
// cuVSLAM's world.
#pragma once

#include <cuvslam/cuvslam2.h>
#include <pose_engine_api/resolved_setup.hpp>

namespace pose_provider
{

/** @brief Whether cuVSLAM models @p model exactly. */
bool cuvslam_supports(DistortionModel model);

/** @brief One camera per stream, in the order of `setup.streams`; no IMU. */
cuvslam::Rig make_cuvslam_rig(const ResolvedPoseSetup& setup);

Transform from_cuvslam(const cuvslam::Pose& pose);

} // namespace pose_provider
