# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

add_library(camera_orbbec_ego_core STATIC
    inc/camera_orbbec_ego/ego_backend.hpp
    inc/camera_orbbec_ego/stereo_pairs.hpp
    ego_backend.cpp
    calibration.cpp
    controls.cpp
    device.cpp
    device.hpp
)
target_include_directories(camera_orbbec_ego_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)
target_link_libraries(camera_orbbec_ego_core
    PUBLIC camera::camera
    PRIVATE ob::OrbbecSDK glm::glm yaml-cpp::yaml-cpp log_bridge::log_bridge_core Threads::Threads
)
add_library(camera_orbbec_ego::camera_orbbec_ego_core ALIAS camera_orbbec_ego_core)
