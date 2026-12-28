# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

find_package(Threads REQUIRED)

add_executable(camera_oak_tests
    test_camera_oak.cpp
)

target_link_libraries(camera_oak_tests PRIVATE
    camera_oak::camera_oak_core
    camera_plugin_test_support
    camera::camera
    Catch2::Catch2WithMain
    Threads::Threads
)

# The device cases start the plugin as a process of its own.
target_compile_definitions(camera_oak_tests PRIVATE
    CAMERA_OAK_EXECUTABLE="$<TARGET_FILE:camera_oak_plugin>"
)
add_dependencies(camera_oak_tests camera_oak_plugin)
# That path is into the build tree, so this binary only runs where it was built: keep it off
# the venv PATH of a pip build.
set_target_properties(camera_oak_tests PROPERTIES ISAACTELEOP_NEEDS_SOURCE_TREE TRUE)

message(STATUS "camera_oak_tests target enabled with Catch2")
# A device is opened by one process at a time, so the cases that use it do not run side by side.
catch_discover_tests(camera_oak_tests ADD_TAGS_AS_LABELS PROPERTIES RESOURCE_LOCK oak_camera)
