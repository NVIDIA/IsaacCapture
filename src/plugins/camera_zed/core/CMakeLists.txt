# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The plugin's capture code: the only place that sees the ZED SDK.
add_library(camera_zed_core STATIC
    zed_backend.cpp
    inc/camera_zed/zed_backend.hpp
)

target_include_directories(camera_zed_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

# The SDK's headers are a vendor's: they are kept out of the project's warning set.
target_include_directories(camera_zed_core SYSTEM PRIVATE
    ${ZED_SDK_INCLUDE_DIR}
)

target_link_libraries(camera_zed_core
    PUBLIC
        camera::camera
    PRIVATE
        ${ZED_SDK_LIBRARY}
        CUDA::cuda_driver
        log_bridge::log_bridge_core
        Threads::Threads
)

add_library(camera_zed::camera_zed_core ALIAS camera_zed_core)
