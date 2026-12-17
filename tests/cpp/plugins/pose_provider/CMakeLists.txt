# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(testing)

# The cuVSLAM test links that adapter's make_pose_engine(), which cannot link beside the stub's.
if(POSE_ENGINE_CUVSLAM)
    add_subdirectory(cuvslam)
endif()

add_executable(pose_provider_tests
    mcap_impl.cpp
    test_camera_input.cpp
    test_camera_reader_input.cpp
    test_cuvslam_trust.cpp
    test_plugin_options.cpp
    test_pose_provider.cpp
    test_stub_contract.cpp
    test_undistort.cpp
)

# The fixtures, which link the camera library, come first. Listed after the core, the camera library's FlatBuffers
# archive follows the static OpenXR loader, whose std::string references then link FlatBuffers' schema parser into the
# test.
target_link_libraries(pose_provider_tests
    PRIVATE
        pose_provider::pose_provider_testing
        Catch2::Catch2WithMain
        camera::camera
        isaacteleop_schema
        mcap::mcap
        pose_provider::pose_camera_input
        pose_provider::pose_camera_reader
        pose_provider::pose_engine_cuvslam_trust
        pose_provider::pose_engine_stub
        pose_provider::pose_provider_core
        pose_provider::pose_undistort
)

# The copy of plugin.yaml beside the plugin executable, which the plugin launcher reads, and the plugin, which the
# option tests run.
target_compile_definitions(pose_provider_tests
    PRIVATE
        POSE_PROVIDER_MANIFEST="$<TARGET_FILE_DIR:pose_provider_plugin>/plugin.yaml"
        POSE_PROVIDER_PLUGIN="$<TARGET_FILE:pose_provider_plugin>"
)
# A compile definition adds no build dependency.
add_dependencies(pose_provider_tests pose_provider_plugin)

catch_discover_tests(pose_provider_tests ADD_TAGS_AS_LABELS)
