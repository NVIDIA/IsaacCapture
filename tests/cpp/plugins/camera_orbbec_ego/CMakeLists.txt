# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_orbbec_ego_tests test_camera_orbbec_ego.cpp)
target_link_libraries(camera_orbbec_ego_tests PRIVATE
    camera_orbbec_ego::camera_orbbec_ego_core
    camera_plugin_test_support
    Catch2::Catch2WithMain
)
target_compile_definitions(camera_orbbec_ego_tests PRIVATE
    EGO_PLUGIN="$<TARGET_FILE:camera_orbbec_ego_plugin>"
)
add_dependencies(camera_orbbec_ego_tests camera_orbbec_ego_plugin camera_bench)
set_target_properties(camera_orbbec_ego_tests PROPERTIES ISAACTELEOP_NEEDS_SOURCE_TREE TRUE)
catch_discover_tests(camera_orbbec_ego_tests ADD_TAGS_AS_LABELS PROPERTIES RESOURCE_LOCK orbbec_ego_camera)
