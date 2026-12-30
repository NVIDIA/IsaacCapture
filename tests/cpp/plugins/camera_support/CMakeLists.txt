# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# What the tests of the camera plugins share: the executable a case starts, a plugin as a
# process, and what holds for the frame sets of every real camera. Headers only.
add_library(camera_plugin_test_support INTERFACE)

target_include_directories(camera_plugin_test_support INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(camera_plugin_test_support INTERFACE
    camera::camera
    Catch2::Catch2
)
