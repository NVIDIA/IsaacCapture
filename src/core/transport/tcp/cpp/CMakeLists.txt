# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# Blocking TCP byte stream (static; consumed in-tree via transport::transport_tcp)
add_library(transport_tcp STATIC
    tcp_socket.cpp
    inc/tcp/tcp_socket.hpp
)

target_include_directories(transport_tcp
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

add_library(transport::transport_tcp ALIAS transport_tcp)
