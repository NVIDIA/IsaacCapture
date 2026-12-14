# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)
add_executable(media_transport_message_tests test_messages.cpp)
target_link_libraries(media_transport_message_tests PRIVATE media_transport::native Threads::Threads)
add_test(NAME media_transport_messages COMMAND media_transport_message_tests)
