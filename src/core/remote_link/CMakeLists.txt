# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(NOT TARGET transport::transport_tcp)
    message(STATUS "Skipping remote_link (needs transport::transport_tcp, Linux only)")
    return()
endif()

add_subdirectory(cpp)

if(BUILD_PYTHON_BINDINGS)
    add_subdirectory(python)
endif()
