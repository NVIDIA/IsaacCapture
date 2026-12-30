# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# What a camera plays, without the decoder: its options, its recordings as mapped files, and
# their access units. It links no CUDA and no codec, so its tests run where there is no driver.
add_library(camera_replay_recording STATIC
    annexb.cpp
    recording.cpp
    inc/camera_replay_recording/annexb.hpp
    inc/camera_replay_recording/recording.hpp
)

target_include_directories(camera_replay_recording INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(camera_replay_recording
    PUBLIC
        camera::camera
)

add_library(camera_replay::camera_replay_recording ALIAS camera_replay_recording)
