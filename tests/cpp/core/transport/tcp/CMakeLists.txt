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

# send() calls of transport_tcp (a static library) reach the test's __wrap_send, which hands them to the real send()
# unless a test asks it to take only a few bytes per call; nothing in the library changes for it.
target_link_options(transport_tcp_tests PRIVATE "LINKER:--wrap=send")

message(STATUS "transport_tcp_tests target enabled with Catch2")
catch_discover_tests(transport_tcp_tests ADD_TAGS_AS_LABELS)
