# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(NOT TARGET remote_link::remote_link)
    return()
endif()

# Header-only INTERFACE library exposing <remote_link_test_support/test_sockets.hpp>: a socket whose descriptor
# a test can reach and a listening socket, for the tests of the remote link and of the remote sessions.
add_library(remote_link_test_support INTERFACE)
target_include_directories(remote_link_test_support INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)
target_link_libraries(remote_link_test_support INTERFACE
    remote_link::remote_link
)
add_library(remote_link_test_support::remote_link_test_support ALIAS remote_link_test_support)
