# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(umi_gripper_core STATIC
    calibration.cpp
    protocol.cpp
    serial.cpp
    inc/umi_gripper/calibration.hpp
    inc/umi_gripper/protocol.hpp
    inc/umi_gripper/serial.hpp
)
target_include_directories(umi_gripper_core INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>)
target_link_libraries(umi_gripper_core PRIVATE yaml-cpp::yaml-cpp)
add_library(umi_gripper::core ALIAS umi_gripper_core)
