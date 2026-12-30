# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The cases of the replay camera plugin that need no decoder. The executable links no CUDA,
# so it runs where there is no NVIDIA driver; the cases that decode are in camera_replay_tests.
add_executable(camera_replay_recording_tests
    test_annexb.cpp
    test_recording.cpp
)

target_link_libraries(camera_replay_recording_tests PRIVATE
    camera_replay::camera_replay_recording
    test_support::temporary_directory
    camera::camera
    Catch2::Catch2WithMain
)

add_test(NAME camera_replay_recording COMMAND camera_replay_recording_tests)
set_tests_properties(camera_replay_recording PROPERTIES LABELS "unit;camera_replay")
