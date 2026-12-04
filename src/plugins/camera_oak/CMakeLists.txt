# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The OAK camera plugin: Luxonis OAK cameras through DepthAI, served to readers like any
# camera's. Built with -DBUILD_PLUGIN_CAMERA_OAK=ON where DepthAI is installed.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping camera_oak plugin (Linux only)")
    return()
endif()

# An installed DepthAI, version 3: point depthai_DIR or CMAKE_PREFIX_PATH at it when it is not
# in a default place. It is asked for by version, so that an older one, which has another
# interface, is passed over.
find_package(depthai 3 CONFIG QUIET)
if(NOT depthai_FOUND)
    message(WARNING "Skipping camera_oak plugin: DepthAI 3 was not found. Install it, or set depthai_DIR to the folder of its CMake package.")
    return()
endif()

# app/ copies the manifest next to the executable, which makes that directory one the plugin
# manager can start the plugin from.
set(CAMERA_OAK_PLUGIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")

add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md DESTINATION plugins/camera_oak)
