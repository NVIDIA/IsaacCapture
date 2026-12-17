# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The plugin's capture code: the only place that sees SIPL, NvSci and the board's buffer library.
add_library(camera_sipl_core STATIC
    sipl_backend.cpp
    inc/camera_sipl/sipl_backend.hpp
)

target_include_directories(camera_sipl_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)
target_include_directories(camera_sipl_core SYSTEM PRIVATE
    ${CAMERA_SIPL_INCLUDE_DIR}
    ${CAMERA_SIPL_QUERY_INCLUDE_DIR}
    ${CAMERA_SIPL_NVSCI_INCLUDE_DIR}
    ${CAMERA_JETSON_INCLUDE_DIR}
)

target_link_libraries(camera_sipl_core
    PUBLIC
        camera::camera
    PRIVATE
        ${CAMERA_SIPL_LIBRARY}
        ${CAMERA_SIPL_QUERY_LIBRARY}
        ${CAMERA_SIPL_NVSCIBUF_LIBRARY}
        ${CAMERA_SIPL_NVSCISYNC_LIBRARY}
        ${CAMERA_SIPL_BUFFER_NVSCI_LIBRARY}
        ${CAMERA_SIPL_BUFFER_LIBRARY}
        log_bridge::log_bridge_core
        Threads::Threads
)

add_library(camera_sipl::camera_sipl_core ALIAS camera_sipl_core)
