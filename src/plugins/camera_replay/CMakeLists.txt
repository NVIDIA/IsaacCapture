# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The replay camera plugin: recorded H.264 and HEVC files, decoded by the hardware video
# decoder and served to readers like any camera's. Built with -DBUILD_PLUGIN_CAMERA_REPLAY=ON,
# which turns the decoder (media_codec) on.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping camera_replay plugin (Linux only)")
    return()
endif()

# The decoder is there when the CUDA Toolkit is: the option turns it on in the top-level
# CMakeLists.txt, and leaves it off with a warning where the toolkit is missing.
if(NOT TARGET media_codec::media_codec)
    message(WARNING "Skipping camera_replay plugin: the hardware video decoder (media_codec) is not built.")
    return()
endif()

# app/ copies the manifest next to the executable, which makes that directory one the plugin
# manager can start the plugin from.
set(CAMERA_REPLAY_PLUGIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")

add_subdirectory(recording)
add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md DESTINATION plugins/camera_replay)
