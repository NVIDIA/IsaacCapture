# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Header-only settings, trust rules, map-correction check and SlamWorld anchoring of the cuVSLAM adapter, on plain
# values; engine API and standard library only.
add_library(pose_engine_cuvslam_trust INTERFACE)

target_include_directories(pose_engine_cuvslam_trust
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(pose_engine_cuvslam_trust
    INTERFACE
        pose_provider::pose_engine_api
)

add_library(pose_provider::pose_engine_cuvslam_trust ALIAS pose_engine_cuvslam_trust)
