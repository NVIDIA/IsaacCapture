# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
option(BUILD_MEDIA_TRANSPORT_TCP "Build the TCP encoded-video backend" ON)
add_subdirectory(inc)
add_library(media_transport STATIC transport.cpp)
add_library(media_transport::media_transport ALIAS media_transport)
target_compile_features(media_transport PUBLIC cxx_std_20)
target_link_libraries(media_transport PUBLIC media_transport::contract)
if(BUILD_MEDIA_TRANSPORT_TCP)
    add_subdirectory(backends/tcp)
    target_compile_definitions(media_transport PRIVATE BUILD_MEDIA_TRANSPORT_TCP=1)
    target_link_libraries(media_transport PRIVATE media_transport_tcp)
endif()
