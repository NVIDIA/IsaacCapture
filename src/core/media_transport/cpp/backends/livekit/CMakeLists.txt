# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(LiveKit 1.13.1 EXACT CONFIG REQUIRED)
add_library(media_transport_livekit STATIC livekit.cpp livekit_rtp.cpp)
target_link_libraries(media_transport_livekit PRIVATE media_transport::contract LiveKit::livekit log_bridge::log_bridge_core)
option(BUILD_MEDIA_LIVEKIT_RTP "Build the LiveKit RTP receive helper" OFF)
if(BUILD_MEDIA_LIVEKIT_RTP)
    add_subdirectory(rtp)
endif()
