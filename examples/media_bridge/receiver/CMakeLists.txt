# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(SDL2 REQUIRED CONFIG)
find_package(Threads REQUIRED)
add_executable(media_bridge_receiver main.cpp)
target_compile_features(media_bridge_receiver PRIVATE cxx_std_20)
target_link_libraries(media_bridge_receiver PRIVATE media_profiling::video media_transport::providers SDL2::SDL2 Threads::Threads log_bridge::log_bridge_core)
