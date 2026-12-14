# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_bridge_streams main.cpp)
target_link_libraries(media_bridge_streams PRIVATE media_transport::providers media_profiling::video log_bridge::log_bridge_core)
