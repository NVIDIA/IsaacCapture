# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The V4L2 camera plugin: cameras the Linux kernel has a video capture driver for, such as
# USB cameras, served to readers like any camera's. It needs the kernel's headers and no SDK,
# so it has no build option of its own and is built with the plugins.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping camera_v4l2 plugin (Linux only)")
    return()
endif()

# app/ copies the manifest next to the executable, which makes that directory one the plugin
# manager can start the plugin from.
set(CAMERA_V4L2_PLUGIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")

add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md DESTINATION plugins/camera_v4l2)
