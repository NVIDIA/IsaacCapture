# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT TARGET remote_link::remote_link)
    return()
endif()

# <test_support/remote_link_sockets.hpp>: a socket whose descriptor a test can reach and a listening socket, for
# the tests of the remote link and of the remote sessions.
add_library(test_remote_link_sockets INTERFACE)
target_include_directories(test_remote_link_sockets INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
)
target_link_libraries(test_remote_link_sockets INTERFACE
    remote_link::remote_link
)
add_library(test_support::remote_link_sockets ALIAS test_remote_link_sockets)
