# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(remote_device_bridge_server_tests
    test_bridge_server.cpp
    test_latency_stats.cpp
)

target_link_libraries(remote_device_bridge_server_tests PRIVATE
    Teleop::remote_device_bridge_server
    Teleop::remote_plugin_session
    Catch2::Catch2WithMain
)

# send() and recv() of the bridge code linked in here (static libraries) reach the test's __wrap_send/__wrap_recv, which
# pass them to the real calls unless a test asks for a slow link; nothing in the libraries changes for it.
target_link_options(remote_device_bridge_server_tests PRIVATE "LINKER:--wrap=send" "LINKER:--wrap=recv")

catch_discover_tests(remote_device_bridge_server_tests ADD_TAGS_AS_LABELS)
