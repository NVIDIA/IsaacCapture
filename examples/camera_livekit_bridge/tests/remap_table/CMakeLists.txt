# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Needs no CUDA device: the table file and the CPU reference of the rectify step.
add_executable(test_remap_table test_remap_table.cpp)

target_link_libraries(test_remap_table
    PRIVATE
        camera_livekit_bridge::remap_table
)

target_compile_options(test_remap_table PRIVATE -Wall -Wextra)

add_test(NAME remap_table COMMAND test_remap_table)
