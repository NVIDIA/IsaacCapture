# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_transport_streams_test main.cpp)
target_link_libraries(media_transport_streams_test PRIVATE media_transport::providers transport::transport_tcp)
add_test(NAME media_transport_continuous_streams COMMAND media_transport_streams_test)
set_tests_properties(media_transport_continuous_streams PROPERTIES TIMEOUT 30)
