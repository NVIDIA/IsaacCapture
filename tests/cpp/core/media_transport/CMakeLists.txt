# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
if(BUILD_MEDIA_TRANSPORT_TCP)
    add_executable(media_transport_video_test main.cpp)
    target_link_libraries(media_transport_video_test PRIVATE media_transport::media_transport transport::transport_tcp)
    add_test(NAME media_transport_video COMMAND media_transport_video_test)
    set_tests_properties(media_transport_video PROPERTIES TIMEOUT 20)
endif()
