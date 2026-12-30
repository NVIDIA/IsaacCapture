# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
if(BUILD_MEDIA_TRANSPORT_TCP)
    add_executable(media_transport_video_test main.cpp)
    target_link_libraries(media_transport_video_test PRIVATE media_transport::media_transport transport::transport_tcp Catch2::Catch2WithMain)
    catch_discover_tests(media_transport_video_test TEST_PREFIX "media_transport_" ADD_TAGS_AS_LABELS PROPERTIES TIMEOUT 20)
endif()
