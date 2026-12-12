# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_transport_tcp_test main.cpp)
target_link_libraries(media_transport_tcp_test PRIVATE media_transport::providers media_codec::encoder transport::transport_tcp media_profiling::video)
add_test(NAME media_transport_tcp_baseline COMMAND media_transport_tcp_test)
set_tests_properties(media_transport_tcp_baseline PROPERTIES TIMEOUT 30)

foreach(codec hevc av1)
    add_test(NAME media_transport_tcp_${codec} COMMAND media_transport_tcp_test ${codec})
    set_tests_properties(media_transport_tcp_${codec} PROPERTIES TIMEOUT 30)
    set_tests_properties(media_transport_tcp_${codec} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
