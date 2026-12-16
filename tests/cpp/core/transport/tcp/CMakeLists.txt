# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

add_executable(transport_tcp_tests
    test_tcp_socket.cpp
)

target_link_libraries(transport_tcp_tests PRIVATE
    transport::transport_tcp
    Catch2::Catch2WithMain
)

# Interpose the actual gather-write syscall to exercise partial progress and deadlines.
target_link_options(transport_tcp_tests PRIVATE "LINKER:--wrap=sendmsg")

message(STATUS "transport_tcp_tests target enabled with Catch2")
catch_discover_tests(transport_tcp_tests ADD_TAGS_AS_LABELS)
