# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

# The remote sessions are part of deviceio_session where the remote link is built.
if(NOT TARGET remote_link::remote_link)
    message(STATUS "Skipping remote_deviceio_session_tests (needs remote_link::remote_link, Linux only)")
    return()
endif()

set(REMOTE_DEVICEIO_SESSION_TEST_SOURCES
    test_remote_session.cpp
)
list(APPEND REMOTE_DEVICEIO_SESSION_TEST_SOURCES
    test_remote_session_link.cpp
    test_remote_session_robot_state.cpp
)

add_executable(remote_deviceio_session_tests ${REMOTE_DEVICEIO_SESSION_TEST_SOURCES})

target_link_libraries(remote_deviceio_session_tests PRIVATE
    test_support::remote_link_sockets
    deviceio::deviceio_session
    deviceio::deviceio_trackers
    deviceio::replay_trackers
    mcap::mcap_core
    test_support::fake_tensor_runtime
    Catch2::Catch2WithMain
)

# Observe the upgrade read and the HELLO_ACK condition wait in the test executable only.
target_link_options(remote_deviceio_session_tests PRIVATE
    "LINKER:--wrap=poll"
    "LINKER:--wrap=pthread_cond_clockwait"
    "LINKER:--wrap=pthread_cond_timedwait"
)

message(STATUS "remote_deviceio_session_tests target enabled with Catch2")
# The link logs through its own sinks: keep their file in the build tree, and off a forwarding socket an interactive
# shell may be exporting. One value per property: catch_discover_tests re-splits a ';' list into further
# property names, which also drops the SKIP_RETURN_CODE it appends, so a SKIP() would fail.
catch_discover_tests(remote_deviceio_session_tests
    PROPERTIES
        ENVIRONMENT "ISAACCAPTURE_LOG_DIR=${CMAKE_CURRENT_BINARY_DIR}/logs"
        ENVIRONMENT_MODIFICATION "ISAACCAPTURE_LOG_SOCKET=unset:"
)
