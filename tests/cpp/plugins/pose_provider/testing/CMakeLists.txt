# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Header-only fixtures shared by the Pose Provider test executables: <pose_provider_testing/...>.
add_library(pose_provider_testing INTERFACE)

target_include_directories(pose_provider_testing
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(pose_provider_testing
    INTERFACE
        pose_provider::pose_camera_input
)

add_library(pose_provider::pose_provider_testing ALIAS pose_provider_testing)
