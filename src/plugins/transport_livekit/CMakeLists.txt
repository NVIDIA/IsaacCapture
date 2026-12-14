# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
option(MEDIA_BRIDGE_GPU "CUDA decode and GPU viewer" OFF)
option(MEDIA_BRIDGE_LIVEKIT_RTP "Build patch-free RTP receive plugin" OFF)
if(MEDIA_BRIDGE_LIVEKIT_RTP AND NOT TARGET media_codec::decoder)
    add_subdirectory("${PROJECT_SOURCE_DIR}/src/core/media_codec/decoder" "${CMAKE_CURRENT_BINARY_DIR}/shared_decoder")
endif()
find_package(LiveKit 1.13.1 EXACT CONFIG REQUIRED)
add_subdirectory(cpp)
add_subdirectory(setup)
if(MEDIA_BRIDGE_LIVEKIT_RTP)
    add_subdirectory(rtp/cpp)
endif()
