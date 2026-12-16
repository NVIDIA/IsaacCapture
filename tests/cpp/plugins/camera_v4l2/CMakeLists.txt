# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

find_package(Threads REQUIRED)

add_executable(camera_v4l2_tests
    test_camera_v4l2.cpp
)

target_link_libraries(camera_v4l2_tests PRIVATE
    camera_v4l2::camera_v4l2_core
    camera_plugin_test_support
    camera::camera
    Catch2::Catch2WithMain
    Threads::Threads
)

# The device cases start the plugin as a process of its own.
target_compile_definitions(camera_v4l2_tests PRIVATE
    CAMERA_V4L2_EXECUTABLE="$<TARGET_FILE:camera_v4l2_plugin>"
)
add_dependencies(camera_v4l2_tests camera_v4l2_plugin)
# That path is into the build tree, so this binary only runs where it was built: keep it off
# the venv PATH of a pip build.
set_target_properties(camera_v4l2_tests PROPERTIES ISAACTELEOP_NEEDS_SOURCE_TREE TRUE)

message(STATUS "camera_v4l2_tests target enabled with Catch2")
# A device streams for one process at a time, so the cases that use it do not run side by side.
catch_discover_tests(camera_v4l2_tests ADD_TAGS_AS_LABELS PROPERTIES RESOURCE_LOCK v4l2_camera)
