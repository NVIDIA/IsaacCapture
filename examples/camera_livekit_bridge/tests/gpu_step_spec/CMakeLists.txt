# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Needs no CUDA device: the header under test includes no CUDA header. The target is linked for its include path.
add_executable(test_gpu_step_spec test_gpu_step_spec.cpp)

target_link_libraries(test_gpu_step_spec
    PRIVATE
        camera_livekit_bridge::gpu_ops
)

target_compile_options(test_gpu_step_spec PRIVATE -Wall -Wextra)

add_test(NAME gpu_step_spec COMMAND test_gpu_step_spec)
