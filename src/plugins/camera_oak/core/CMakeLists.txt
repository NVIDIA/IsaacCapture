# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The plugin's capture code: the only place that sees DepthAI.
add_library(camera_oak_core STATIC
    oak_backend.cpp
    inc/camera_oak/oak_backend.hpp
)

target_include_directories(camera_oak_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(camera_oak_core
    PUBLIC
        camera::camera
    PRIVATE
        depthai::core
        log_bridge::log_bridge_core
        Threads::Threads
)

add_library(camera_oak::camera_oak_core ALIAS camera_oak_core)
