# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# <test_support/fake_tensor_runtime.hpp>: tensor collections served from memory, so a live schema tracker runs
# without an OpenXR runtime.
add_library(test_fake_tensor_runtime INTERFACE)
target_include_directories(test_fake_tensor_runtime INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
)
target_link_libraries(test_fake_tensor_runtime INTERFACE
    oxr::oxr_utils
    Teleop::openxr_extensions
)
add_library(test_support::fake_tensor_runtime ALIAS test_fake_tensor_runtime)
