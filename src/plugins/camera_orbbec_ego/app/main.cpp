// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_plugin.hpp>
#include <camera_orbbec_ego/ego_backend.hpp>

int main(int argc, char** argv)
{
    return core::camera::run_camera_plugin(argc, argv, plugins::camera_orbbec_ego::ego_backend());
}
