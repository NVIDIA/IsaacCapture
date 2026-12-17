# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The camera input over the camera interface's CameraReader. Its header shows only the camera input interface, so the
# camera library's reader stays private to it.
add_library(pose_camera_reader STATIC
    camera_reader_input.cpp
    inc/pose_camera_reader/camera_reader_input.hpp
)

target_include_directories(pose_camera_reader
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(pose_camera_reader
    PUBLIC
        pose_provider::pose_camera_input
    PRIVATE
        camera::camera
        log_bridge::log_bridge_core
        Threads::Threads
)

add_library(pose_provider::pose_camera_reader ALIAS pose_camera_reader)
