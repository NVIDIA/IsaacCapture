# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping camera_argus plugin (Linux only)")
    return()
endif()

# Argus is a Jetson's: its headers come with the Jetson Multimedia API and its libraries with
# the board's software. Argus runs in the plugin's process, which then owns the board's cameras and
# needs nvargus-daemon stopped; CAMERA_ARGUS_USE_DAEMON makes the plugin a client of that
# daemon instead, beside the board's other camera programs, at the cost of a call to the
# daemon for everything it asks about an image.
option(CAMERA_ARGUS_USE_DAEMON "Have the camera_argus plugin talk to nvargus-daemon instead of running Argus itself" OFF)
set(_jetson_library_dirs /usr/lib/aarch64-linux-gnu/tegra /usr/lib/aarch64-linux-gnu/nvidia)
find_path(CAMERA_ARGUS_INCLUDE_DIR Argus/Argus.h
    PATHS /usr/src/jetson_multimedia_api/argus/include
    DOC "Where the Jetson Multimedia API's Argus headers are"
)
find_path(CAMERA_JETSON_INCLUDE_DIR nvbufsurface.h
    PATHS /usr/src/jetson_multimedia_api/include
    DOC "Where the Jetson Multimedia API's nvbufsurface.h is"
)
# A cache variable for each, so that changing the option in a build tree changes the library.
if(CAMERA_ARGUS_USE_DAEMON)
    find_library(CAMERA_ARGUS_DAEMON_LIBRARY nvargus_socketclient PATHS ${_jetson_library_dirs})
    set(_argus_library ${CAMERA_ARGUS_DAEMON_LIBRARY})
else()
    find_library(CAMERA_ARGUS_LIBRARY nvargus PATHS ${_jetson_library_dirs})
    set(_argus_library ${CAMERA_ARGUS_LIBRARY})
endif()
find_library(CAMERA_ARGUS_BUFFER_LIBRARY NAMES nvbufsurface libnvbufsurface.so.1.0.0 PATHS ${_jetson_library_dirs})
find_library(CAMERA_ARGUS_EGL_LIBRARY NAMES EGL libEGL.so.1)
if(NOT CAMERA_ARGUS_INCLUDE_DIR OR NOT CAMERA_JETSON_INCLUDE_DIR OR NOT _argus_library OR
   NOT CAMERA_ARGUS_BUFFER_LIBRARY OR NOT CAMERA_ARGUS_EGL_LIBRARY)
    message(WARNING "Skipping camera_argus plugin: Argus was not found. It builds on a Jetson with the Jetson Multimedia API installed (nvidia-l4t-jetson-multimedia-api).")
    return()
endif()
# The camera library has dmabuf memory, which the plugin publishes in, only with CUDA.
if(NOT CUDAToolkit_FOUND)
    message(WARNING "Skipping camera_argus plugin: the CUDA Toolkit, which the camera library needs for dmabuf memory, was not found.")
    return()
endif()

set(CAMERA_ARGUS_PLUGIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")

add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md DESTINATION plugins/camera_argus)
