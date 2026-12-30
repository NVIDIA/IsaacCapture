# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The plugin's capture code, and the only place that sees the decoder. Kept apart from the
# executable so that the tests can play a recording without the plugin's process.
add_library(camera_replay_core STATIC
    replay_backend.cpp
    inc/camera_replay/replay_backend.hpp
)

target_include_directories(camera_replay_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(camera_replay_core
    PUBLIC
        camera::camera
    PRIVATE
        camera_replay::camera_replay_recording
        media_codec::media_codec
        log_bridge::log_bridge_core
        Threads::Threads
)

add_library(camera_replay::camera_replay_core ALIAS camera_replay_core)
