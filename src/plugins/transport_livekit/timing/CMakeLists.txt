# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(media_bridge_timing INTERFACE)
add_library(media_bridge::timing ALIAS media_bridge_timing)
target_include_directories(media_bridge_timing INTERFACE inc)
target_link_libraries(media_bridge_timing INTERFACE media_transport::native)
