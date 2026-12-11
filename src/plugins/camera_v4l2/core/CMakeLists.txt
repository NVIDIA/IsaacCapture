# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The plugin's capture code: video capture devices through the kernel's V4L2 interface. Kept
# apart from the executable so that the tests can open cameras without the plugin's process.
add_library(camera_v4l2_core STATIC
    v4l2_backend.cpp
    inc/camera_v4l2/v4l2_backend.hpp
)

target_include_directories(camera_v4l2_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(camera_v4l2_core
    PUBLIC
        camera::camera
    PRIVATE
        log_bridge::log_bridge_core
        Threads::Threads
)

add_library(camera_v4l2::camera_v4l2_core ALIAS camera_v4l2_core)
