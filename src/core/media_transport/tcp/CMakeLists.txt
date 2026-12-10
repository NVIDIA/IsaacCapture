# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
if(NOT TARGET media_codec::decoder)
    add_subdirectory("${PROJECT_SOURCE_DIR}/src/core/media_codec/decoder" "${CMAKE_CURRENT_BINARY_DIR}/decoder")
endif()
find_package(Threads REQUIRED)
add_library(media_transport_providers STATIC provider.cpp tcp.cpp)
add_library(media_transport::providers ALIAS media_transport_providers)
target_include_directories(media_transport_providers INTERFACE inc)
target_link_libraries(media_transport_providers PUBLIC media_transport::native PRIVATE media_codec::decoder transport::transport_tcp Threads::Threads)
