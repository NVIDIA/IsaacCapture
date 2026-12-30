# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The remap table file, and the per-pixel sampling the rectify kernels share with their CPU reference. Nothing here
# includes a CUDA header, so it builds and is tested without a device.
add_library(remap_table STATIC remap_table.cpp)

target_include_directories(remap_table
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_compile_options(remap_table PRIVATE -Wall -Wextra)

add_library(camera_livekit_bridge::remap_table ALIAS remap_table)
