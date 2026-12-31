# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_transport_livekit_process_test main.cpp
    "${PROJECT_SOURCE_DIR}/src/core/media_transport/cpp/backends/livekit/helper_process.cpp")
target_include_directories(media_transport_livekit_process_test PRIVATE
    "${PROJECT_SOURCE_DIR}/src/core/media_transport/cpp/backends")
target_link_libraries(media_transport_livekit_process_test PRIVATE media_transport::contract Threads::Threads)
add_test(NAME media_transport_livekit_process COMMAND media_transport_livekit_process_test)
set_tests_properties(media_transport_livekit_process PROPERTIES TIMEOUT 45)
