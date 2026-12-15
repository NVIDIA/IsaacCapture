# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(media_bridge_settings STATIC settings.cpp)
add_library(media_bridge::settings ALIAS media_bridge_settings)
target_include_directories(media_bridge_settings INTERFACE inc)
target_compile_features(media_bridge_settings PUBLIC cxx_std_20)
target_link_libraries(media_bridge_settings PUBLIC media_transport::media_transport PRIVATE yaml-cpp::yaml-cpp)
