# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(media_profiling INTERFACE)
add_library(media_profiling::video ALIAS media_profiling)
target_include_directories(media_profiling INTERFACE inc)
target_link_libraries(media_profiling INTERFACE media_transport::native)
