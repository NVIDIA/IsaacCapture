# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)
add_executable(media_transport_livekit_test main.cpp)
target_link_libraries(media_transport_livekit_test PRIVATE media_transport::media_transport Threads::Threads)
add_test(NAME media_transport_livekit COMMAND media_transport_livekit_test)
set_tests_properties(media_transport_livekit PROPERTIES TIMEOUT 15)
