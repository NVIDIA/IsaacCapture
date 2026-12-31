# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(media_transport_livekit_integration_test main.cpp)
target_link_libraries(media_transport_livekit_integration_test PRIVATE media_transport::media_transport Threads::Threads log_bridge::log_bridge_core)
add_test(NAME media_transport_livekit_integration COMMAND media_transport_livekit_integration_test)
set_tests_properties(media_transport_livekit_integration PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 90 LABELS integration)
