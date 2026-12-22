// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "receiver.hpp"

#include <camera/camera_plugin.hpp>

int main(int argc, char** argv)
{
    return core::camera::run_camera_plugin(argc, argv, plugins::media_bridge::receiver_backend());
}
