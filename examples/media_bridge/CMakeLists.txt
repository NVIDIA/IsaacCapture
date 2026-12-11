# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The media_bridge prototype requires Linux")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(_sender_default ON)
    set(_receiver_default OFF)
else()
    set(_sender_default OFF)
    set(_receiver_default ON)
endif()
option(BUILD_MEDIA_BRIDGE_SENDER "Build camera sender" ${_sender_default})
if(BUILD_MEDIA_BRIDGE_SENDER)
    add_subdirectory(sender)
    add_subdirectory(supervisor)
endif()
option(BUILD_MEDIA_BRIDGE_RECEIVER "Build stock SDK receiver and SDL window" ${_receiver_default})
if(BUILD_MEDIA_BRIDGE_RECEIVER)
    add_subdirectory(receiver)
endif()

add_subdirectory(messages)
