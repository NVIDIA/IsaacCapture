# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(SDL2 REQUIRED CONFIG)
find_package(Threads REQUIRED)
add_executable(media_bridge_receiver main.cpp)
target_compile_features(media_bridge_receiver PRIVATE cxx_std_20)
target_link_libraries(media_bridge_receiver PRIVATE media_transport::native SDL2::SDL2 Threads::Threads log_bridge::log_bridge_core)

option(BUILD_MEDIA_BRIDGE_XR "Enable OpenXR stereo display in the media bridge receiver" OFF)
if(BUILD_MEDIA_BRIDGE_XR)
    if(NOT TARGET viz::layers)
        message(FATAL_ERROR "BUILD_MEDIA_BRIDGE_XR requires BUILD_VIZ=ON")
    endif()
    target_sources(media_bridge_receiver PRIVATE xr_display.cpp)
    target_compile_definitions(media_bridge_receiver PRIVATE MEDIA_BRIDGE_XR=1)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(media_bridge_receiver PRIVATE viz::layers CUDA::cudart)
endif()
