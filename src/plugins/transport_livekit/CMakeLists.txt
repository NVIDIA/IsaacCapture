# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
option(MEDIA_BRIDGE_GPU "CUDA decode and GPU viewer" OFF)
option(MEDIA_BRIDGE_LIVEKIT_RTP "Build patch-free RTP receive plugin" OFF)
add_subdirectory(timing)
if(MEDIA_BRIDGE_LIVEKIT_RTP)
    add_subdirectory(decoder)
endif()
find_package(LiveKit 1.13.1 EXACT CONFIG REQUIRED)
add_subdirectory(cpp)
add_subdirectory(setup)
if(MEDIA_BRIDGE_LIVEKIT_RTP)
    add_subdirectory(rtp/cpp)
endif()
