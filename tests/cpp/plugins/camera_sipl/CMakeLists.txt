# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

find_package(Threads REQUIRED)

# The rig the cases use: its platform file, the configuration in it, and the two sensors of a
# pair by pipeline index. The default is the two-camera rig whose platform file the camera
# streamer's sender has in the tree.
set(CAMERA_SIPL_TEST_PLATFORM_CONFIG_JSON
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../examples/integrations/camera_streamer/argus_sender/configs/shw5g_csi_cd.json"
    CACHE FILEPATH "The platform file of the rig the camera_sipl tests run on")
set(CAMERA_SIPL_TEST_PLATFORM_CONFIG_NAME "SHW5G_2" CACHE STRING "The configuration in it")
set(CAMERA_SIPL_TEST_LEFT "0" CACHE STRING "The pipeline index of the rig's left sensor")
set(CAMERA_SIPL_TEST_RIGHT "1" CACHE STRING "The pipeline index of the rig's right sensor")

add_executable(camera_sipl_tests
    test_camera_sipl.cpp
)

target_link_libraries(camera_sipl_tests PRIVATE
    camera_sipl::camera_sipl_core
    camera_plugin_test_support
    camera::camera
    Catch2::Catch2WithMain
    Threads::Threads
)

# The device cases start the plugin as a process of its own.
target_compile_definitions(camera_sipl_tests PRIVATE
    CAMERA_SIPL_EXECUTABLE="$<TARGET_FILE:camera_sipl_plugin>"
    CAMERA_SIPL_TEST_PLATFORM_CONFIG_JSON="${CAMERA_SIPL_TEST_PLATFORM_CONFIG_JSON}"
    CAMERA_SIPL_TEST_PLATFORM_CONFIG_NAME="${CAMERA_SIPL_TEST_PLATFORM_CONFIG_NAME}"
    CAMERA_SIPL_TEST_LEFT="${CAMERA_SIPL_TEST_LEFT}"
    CAMERA_SIPL_TEST_RIGHT="${CAMERA_SIPL_TEST_RIGHT}"
)
add_dependencies(camera_sipl_tests camera_sipl_plugin)
# Those paths are into the build and source trees, so this binary only runs where it was
# built: keep it off the venv PATH of a pip build.
set_target_properties(camera_sipl_tests PROPERTIES ISAACTELEOP_NEEDS_SOURCE_TREE TRUE)

message(STATUS "camera_sipl_tests target enabled with Catch2")
# SIPL has the cameras for one process at a time, so the cases that use them do not run side by side.
catch_discover_tests(camera_sipl_tests ADD_TAGS_AS_LABELS PROPERTIES RESOURCE_LOCK sipl_camera)
