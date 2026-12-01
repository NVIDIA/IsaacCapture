# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep status-only clients independent of the host session and its MCAP recorder.
add_library(plugin_device_status_publisher STATIC
    plugin_device_status_publisher.cpp
    inc/plugin_utils/plugin_device_status_publisher.hpp
)
target_include_directories(plugin_device_status_publisher
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)
target_link_libraries(plugin_device_status_publisher
    PUBLIC
        deviceio::deviceio_trackers
        pusherio::pusherio
)
add_library(Teleop::plugin_device_status_publisher ALIAS plugin_device_status_publisher)

# Static library for plugin utilities
add_library(teleop_plugin_utils STATIC
    hand_injector.cpp
    inc/plugin_utils/hand_injector.hpp
    wrist_pose_source.cpp
    inc/plugin_utils/wrist_pose_source.hpp
)

# Dependencies
# deviceio_session/deviceio_trackers are PUBLIC: wrist_pose_source.hpp exposes
# DeviceIOSession, ITracker and ControllerTracker in its interface. log_bridge is
# PUBLIC for the same reason: hand_injector.hpp/wrist_pose_source.hpp each declare
# a std::shared_ptr<spdlog::logger> private member.
target_link_libraries(teleop_plugin_utils
    PUBLIC
        Teleop::plugin_device_status_publisher
    deviceio::deviceio_session
    deviceio::deviceio_trackers
    oxr::oxr_utils
    pusherio::pusherio
    Teleop::openxr_extensions
    OpenXR::openxr_loader
    log_bridge::log_bridge_core
)

# Include directories
target_include_directories(teleop_plugin_utils
    INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

# Alias
add_library(Teleop::plugin_utils ALIAS teleop_plugin_utils)
