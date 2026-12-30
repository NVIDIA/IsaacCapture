# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Needs no CUDA device: the header under test includes no CUDA header. The target is linked for its include path.
add_executable(test_rectify_grid test_rectify_grid.cpp)

target_link_libraries(test_rectify_grid
    PRIVATE
        camera_livekit_bridge::gpu_ops
)

target_compile_options(test_rectify_grid PRIVATE -Wall -Wextra)

add_test(NAME rectify_grid COMMAND test_rectify_grid)
