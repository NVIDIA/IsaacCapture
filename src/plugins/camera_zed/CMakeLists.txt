# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The ZED camera plugin: Stereolabs stereo cameras through the ZED SDK, served to readers like
# any camera's. Built with -DBUILD_PLUGIN_CAMERA_ZED=ON where the SDK is installed.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping camera_zed plugin (Linux only)")
    return()
endif()

# The SDK's headers and its one library are looked up directly, under ZED_SDK_ROOT or the
# installer's default. Its CMake package is not used: it asks for CUDA through a find module
# that CMake no longer ships.
find_path(ZED_SDK_INCLUDE_DIR sl/Camera.hpp
    HINTS "${ZED_SDK_ROOT}" ENV ZED_SDK_ROOT /usr/local/zed
    PATH_SUFFIXES include)
find_library(ZED_SDK_LIBRARY sl_zed
    HINTS "${ZED_SDK_ROOT}" ENV ZED_SDK_ROOT /usr/local/zed
    PATH_SUFFIXES lib)
if(NOT ZED_SDK_INCLUDE_DIR OR NOT ZED_SDK_LIBRARY)
    message(WARNING "Skipping camera_zed plugin: the ZED SDK was not found. Install it, or set ZED_SDK_ROOT to its folder.")
    return()
endif()
# The SDK's headers include CUDA's, and the backend hands the SDK a CUDA context.
if(NOT CUDAToolkit_FOUND)
    message(WARNING "Skipping camera_zed plugin: the CUDA Toolkit, which the ZED SDK's headers need, was not found.")
    return()
endif()

# app/ copies the manifest next to the executable, which makes that directory one the plugin
# manager can start the plugin from.
set(CAMERA_ZED_PLUGIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")

add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md DESTINATION plugins/camera_zed)
