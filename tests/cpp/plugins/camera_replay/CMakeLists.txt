# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

find_package(Threads REQUIRED)

# The cases that decode. The ones that need no decoder are camera_replay_recording_tests.
add_executable(camera_replay_tests
    test_camera_replay.cpp
)

target_link_libraries(camera_replay_tests PRIVATE
    camera_replay::camera_replay_core
    camera_replay::camera_replay_recording
    camera_plugin_test_support
    camera::camera
    Catch2::Catch2WithMain
    Threads::Threads
)

# The recordings the cases play: 12 frames of 320x240, each one flat color, so that a
# frame's place in its recording shows in any of its pixels. Frame n has luma 40 + 16 n in
# pair_left.h264 and single.h265, and 48 + 16 n in pair_right.h264; chroma is U 100, V 160.
# Made with FFmpeg 6.1.1, without B-frames, the encoders' information SEI left out:
#   ffmpeg -f lavfi -i "color=c=black:s=320x240:r=30,format=yuv420p,geq=lum='40+16*N':cb=100:cr=160" \
#       -frames:v 12 -c:v libx264 -preset medium -bf 0 -g 12 -bsf:v filter_units=remove_types=6 \
#       -f h264 pair_left.h264
#   (pair_right.h264: the same with lum='48+16*N')
#   ffmpeg -f lavfi -i "color=c=black:s=320x240:r=30,format=yuv420p,geq=lum='40+16*N':cb=100:cr=160" \
#       -frames:v 12 -c:v libx265 -preset medium -x265-params bframes=0:keyint=12:info=0 \
#       -f hevc single.h265
# They are copied beside the executable, where the cases look for them: the GPU cases also
# run on a machine the binaries were copied to, away from the build and the source tree.
# Copied when the build is configured, which CMake does again when a recording changes.
foreach(_recording pair_left.h264 pair_right.h264 single.h265)
    configure_file("recordings/${_recording}"
        "${CMAKE_CURRENT_BINARY_DIR}/camera_replay_recordings/${_recording}" COPYONLY)
endforeach()

# One case starts the plugin as a process of its own: the one beside this executable when
# there is one, and otherwise the build's.
target_compile_definitions(camera_replay_tests PRIVATE
    CAMERA_REPLAY_EXECUTABLE="$<TARGET_FILE:camera_replay_plugin>"
)
add_dependencies(camera_replay_tests camera_replay_plugin)
# The binary runs where it is copied to with the recordings and the plugin beside it. Without
# them it falls back on that path into the build tree, so it is kept off the venv PATH of a
# pip build, as the other camera tests are.
set_target_properties(camera_replay_tests PROPERTIES ISAACTELEOP_NEEDS_SOURCE_TREE TRUE)

message(STATUS "camera_replay_tests target enabled with Catch2")
catch_discover_tests(camera_replay_tests ADD_TAGS_AS_LABELS)
