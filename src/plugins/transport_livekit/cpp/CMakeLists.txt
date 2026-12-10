# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)
add_library(isaac_transport_livekit_native MODULE plugin.cpp)
target_link_libraries(isaac_transport_livekit_native PRIVATE media_transport::native LiveKit::livekit Threads::Threads log_bridge::log_bridge_core)


target_link_libraries(isaac_transport_livekit_native PRIVATE media_profiling::video)
