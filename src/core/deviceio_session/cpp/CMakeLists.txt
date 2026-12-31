# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# DeviceIOSession — wires trackers to the live factory and runs the update loop.
# ReplaySession — reads recorded tracker data from an MCAP file.
# RemoteSession — reads tracker data from a sample stream.
add_library(deviceio_session STATIC
    mcap_impl.cpp
    deviceio_session.cpp
    replay_session.cpp
    remote_session.cpp
    inc/deviceio_session/deviceio_session.hpp
    inc/deviceio_session/replay_session.hpp
    inc/deviceio_session/remote_session.hpp
)

target_include_directories(deviceio_session
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

# Public headers include oxr_funcs.hpp and oxr_session_handles.hpp. Propagate
# oxr::oxr_utils (OpenXR headers + oxr inc/) and Teleop::openxr_extensions (NVIDIA
# extension headers) so consumers (Python bindings, apps) compile without linking
# live_trackers. The remote session headers expose robot-state types
# (RobotSeriesDeclaration, RobotStateStore).
target_link_libraries(deviceio_session
    PUBLIC
        deviceio::deviceio_base
        oxr::oxr_utils
        Teleop::openxr_extensions
        log_bridge::log_bridge_core
        robot_state::robot_state_publisher
        robot_state::robot_state_store
    PRIVATE
        deviceio::deviceio_trackers
        deviceio::live_trackers
        deviceio::replay_trackers
        mcap::mcap
        mcap::mcap_core
)

# RemoteSessionClient, RemoteSessionHost — tracker data over a network link. Built where the remote link is
# (Linux): remote_link is added after this directory, so its own condition is asked for here. Their headers
# expose remote_link types (LinkOptions, ClockEstimate, ITransport). The definition tells the Python bindings,
# which leave the remote classes out without it.
if(TARGET transport::transport_tcp)
    target_sources(deviceio_session
        PRIVATE
            remote_session_client.cpp
            remote_session_host.cpp
            inc/deviceio_session/remote_session_client.hpp
            inc/deviceio_session/remote_session_host.hpp
    )
    target_link_libraries(deviceio_session PUBLIC remote_link::remote_link)
    target_compile_definitions(deviceio_session PUBLIC DEVICEIO_SESSION_HAVE_REMOTE_LINK)
endif()

add_library(deviceio::deviceio_session ALIAS deviceio_session)
