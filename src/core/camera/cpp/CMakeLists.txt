# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

find_package(Threads REQUIRED)

# The camera library; this module's README.md says what is in it. Linux only.
add_library(camera STATIC
    calibration.cpp
    camera_host.cpp
    camera_plugin.cpp
    camera_reader.cpp
    codec.cpp
    config.cpp
    cuda_pool.cpp
    description.cpp
    endpoint.cpp
    endpoint_path.cpp
    host_pool.cpp
    imu_ring.cpp
    dmabuf_pool.cpp
    message_socket.cpp
    options.cpp
    publisher.cpp
    inc/camera/calibration.hpp
    inc/camera/camera_host.hpp
    inc/camera/camera_plugin.hpp
    inc/camera/camera_reader.hpp
    inc/camera/camera_source.hpp
    inc/camera/config.hpp
    inc/camera/counter_clock.hpp
    inc/camera/cuda_pool.hpp
    inc/camera/endpoint.hpp
    inc/camera/endpoint_path.hpp
    inc/camera/host_pool.hpp
    inc/camera/imu_ring.hpp
    inc/camera/dmabuf_pool.hpp
    inc/camera/message_socket.hpp
    inc/camera/messages.hpp
    inc/camera/options.hpp
    inc/camera/pair_matcher.hpp
    inc/camera/publisher.hpp
    inc/camera/types.hpp
    inc/camera/unique_fd.hpp
)

target_include_directories(camera INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(camera
    PRIVATE
        isaacteleop_schema
        log_bridge::log_bridge_core
        yaml-cpp::yaml-cpp
        Threads::Threads
)

# CUDA memory is built in when the CUDA Toolkit's headers are there. Nothing links CUDA: the
# driver's library is loaded when CUDA memory is first used, so the library and what links it
# run where no NVIDIA driver is installed.
if(CUDAToolkit_FOUND)
    target_compile_definitions(camera PRIVATE CAMERA_HAS_CUDA)
    target_include_directories(camera SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(camera PRIVATE ${CMAKE_DL_LIBS})
endif()

# Dmabuf memory is built in on a Jetson: where the Jetson Multimedia API's headers are, which
# bring the EGL headers that CUDA's EGL interface needs. Nothing links the board's libraries
# either.
find_path(CAMERA_JETSON_INCLUDE_DIR nvbufsurface.h
    PATHS /usr/src/jetson_multimedia_api/include
    DOC "Where the Jetson Multimedia API's nvbufsurface.h is"
)
if(CUDAToolkit_FOUND AND CAMERA_JETSON_INCLUDE_DIR)
    target_compile_definitions(camera PRIVATE CAMERA_HAS_DMABUF)
    target_include_directories(camera SYSTEM PRIVATE ${CAMERA_JETSON_INCLUDE_DIR})
endif()

add_library(camera::camera ALIAS camera)
