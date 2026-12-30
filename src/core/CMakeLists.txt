# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# Generated headers from FlatBuffer schemas with additional utilities.
add_subdirectory(schema)

# Grades one binary schema against another; used by the conform test and by replay.
add_subdirectory(schema_compat)

if(NOT WIN32)
    add_subdirectory(posix_utils)
endif()

# isaaccapture::Logger. Added early -- before any module that might want to
# log during its own construction.
add_subdirectory(log_bridge)

# Chrony evidence parsing and capture-time qualification (no dependency on the rest of the product).
# POSIX clocks only, so the Windows source build skips it.
if(NOT WIN32)
    add_subdirectory(timesync)
endif()

# Build OXR Utils first - header-only utilities (no dependencies)
add_subdirectory(oxr_utils)

# Build Plugin Manager
add_subdirectory(plugin_manager)

# Camera interface: Linux only, for its shared memory and the socket between processes
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(camera)
    add_subdirectory(media_codec)
endif()

# Build OXR library (depends on oxr_utils for types)
add_subdirectory(oxr)

# Build PusherIO library (depends on oxr for session management)
add_subdirectory(pusherio)

# TCP byte-stream sockets (Linux sockets API)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(transport/tcp)
    add_subdirectory(media_transport)
endif()

#   4. deviceio_session        — DeviceIOSession (wires trackers to live factory)
include(${CMAKE_SOURCE_DIR}/cmake/GenerateTrackers.cmake)
isaac_teleop_generate_trackers()

add_subdirectory(deviceio_base)
add_subdirectory(deviceio_trackers)
add_subdirectory(live_trackers)
add_subdirectory(replay_trackers)
add_subdirectory(deviceio_session)

# Build MCAP library (depends on deviceio for DeviceIOSession and tracker interfaces)
add_subdirectory(mcap)

if(BUILD_OVXR_CAMERA_QUADS)
    add_subdirectory(ovxr_pip_layer)
endif()

# CloudXR runtime helper (stages the vendored CloudXR runtime SDK bundle).
# Its pure-Python source lives in src/python/isaaccapture/cloudxr/, as does the
# retargeting engine's and the session manager's.
add_subdirectory(cloudxr)

# Remote session link (transports, messages, Link threads); MCAP- and OpenXR-free.
add_subdirectory(remote_link)

# Per-schema and per-record limits shared by the two ends.
add_subdirectory(robot_state_limits)

# Robot state, server end: keeps the newest record of each series; MCAP-library- and OpenXR-free.
add_subdirectory(robot_state_store)

# Robot state, robot end: record bytes into robot-state link message payloads; MCAP-library- and OpenXR-free.
add_subdirectory(robot_state_publisher)

# Python wheel packaging (combines both modules)
if(BUILD_PYTHON_BINDINGS)
    add_subdirectory(python)
endif()
