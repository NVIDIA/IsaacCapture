# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(OrbbecSDK CONFIG REQUIRED)

add_executable(ego_camera_tests
    test_ego_camera.cpp
    test_raw_calibration.cpp
    test_video_liveness_hardware.cpp
    test_video_liveness.cpp
    test_video_profile.cpp
)

target_include_directories(ego_camera_tests
    PRIVATE
        "${PROJECT_SOURCE_DIR}/src/plugins/orbbec_ego/core"
        "${PROJECT_SOURCE_DIR}/tests/cpp/core/plugin_manager"
)

target_link_libraries(ego_camera_tests
    PRIVATE
        ego::camera_core
        Catch2::Catch2WithMain
        ob::OrbbecSDK
)

catch_discover_tests(ego_camera_tests TEST_SPEC "~[hardware]" ADD_TAGS_AS_LABELS)

add_test(
    NAME ego_script_tests
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_ego_script.sh"
        "${CMAKE_SOURCE_DIR}/src/plugins/orbbec_ego/orbbec_ego.sh"
        $<TARGET_FILE:orbbec_ego_camera_plugin>
)

add_test(
    NAME ego_install_tests
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_ego_install.sh"
        "${CMAKE_SOURCE_DIR}/src/plugins/orbbec_ego/install.sh"
)
