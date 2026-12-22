# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(media_transport_contract INTERFACE)
add_library(media_transport::contract ALIAS media_transport_contract)
target_include_directories(media_transport_contract INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(media_transport_contract INTERFACE cxx_std_20)
