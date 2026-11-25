# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(pose_provider_cuvslam_tests
    test_cuvslam_provider.cpp
    test_cuvslam_trust.cpp
)

target_link_libraries(pose_provider_cuvslam_tests
    PRIVATE
        Catch2::Catch2WithMain
        isaacteleop_schema
        log_bridge::log_bridge_core
        pose_provider::pose_engine_cuvslam
        pose_provider::pose_provider_core
        pose_provider::pose_provider_testing
)

catch_discover_tests(pose_provider_cuvslam_tests ADD_TAGS_AS_LABELS)
