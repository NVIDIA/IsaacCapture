# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(umi_gripper_core STATIC
    calibration.cpp
    protocol.cpp
    serial_device.cpp
    umi_gripper_connection.cpp
    inc/umi_gripper/calibration.hpp
    inc/umi_gripper/protocol.hpp
    inc/umi_gripper/serial_device.hpp
    inc/umi_gripper/umi_gripper_connection.hpp
)
target_include_directories(umi_gripper_core INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>)
target_link_libraries(umi_gripper_core
    PUBLIC isaacteleop_schema
    PRIVATE log_bridge::log_bridge_core yaml-cpp::yaml-cpp
)
add_library(umi_gripper::umi_gripper_core ALIAS umi_gripper_core)
