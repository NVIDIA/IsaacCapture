# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The plugin's capture code: the only place that sees Argus and the board's buffer library.
add_library(camera_argus_core STATIC
    argus_backend.cpp
    inc/camera_argus/argus_backend.hpp
)

target_include_directories(camera_argus_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)
target_include_directories(camera_argus_core SYSTEM PRIVATE
    ${CAMERA_ARGUS_INCLUDE_DIR}
    ${CAMERA_JETSON_INCLUDE_DIR}
)

target_link_libraries(camera_argus_core
    PUBLIC
        camera::camera
    PRIVATE
        ${_argus_library}
        ${CAMERA_ARGUS_BUFFER_LIBRARY}
        ${CAMERA_ARGUS_EGL_LIBRARY}
        log_bridge::log_bridge_core
        Threads::Threads
)

if(CAMERA_ARGUS_USE_DAEMON)
    target_compile_definitions(camera_argus_core PRIVATE CAMERA_ARGUS_USE_DAEMON)
endif()

add_library(camera_argus::camera_argus_core ALIAS camera_argus_core)
