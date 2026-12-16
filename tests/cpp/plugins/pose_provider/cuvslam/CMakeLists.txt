# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(pose_provider_cuvslam_tests
    test_cuvslam_provider.cpp
)

# The fixtures, which link the camera library, come first. Listed after the core, the camera library follows the static
# OpenXR loader, whose std::string references then link the camera library's YAML reader, yaml-cpp and FlatBuffers'
# schema parser into the test.
target_link_libraries(pose_provider_cuvslam_tests
    PRIVATE
        pose_provider::pose_provider_testing
        Catch2::Catch2WithMain
        isaacteleop_schema
        log_bridge::log_bridge_core
        pose_provider::pose_engine_cuvslam
        pose_provider::pose_provider_core
)

catch_discover_tests(pose_provider_cuvslam_tests ADD_TAGS_AS_LABELS)
