# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(LiveKit 1.13.1 EXACT CONFIG REQUIRED)
add_library(media_transport_livekit STATIC livekit.cpp livekit_rtp.cpp helper_process.cpp)
target_link_libraries(media_transport_livekit PRIVATE media_transport::contract LiveKit::livekit log_bridge::log_bridge_core)
find_program(GO_EXECUTABLE go)
if(GO_EXECUTABLE)
    add_subdirectory(rtp)
    include(GNUInstallDirs)
    add_dependencies(media_transport_livekit media_bridge_livekit_rtp)
    target_compile_definitions(media_transport_livekit PRIVATE
        MEDIA_LIVEKIT_RTP_BUILD_PATH="${CMAKE_CURRENT_BINARY_DIR}/rtp/media_bridge_livekit_rtp"
        MEDIA_LIVEKIT_RTP_INSTALL_PATH="${CMAKE_INSTALL_FULL_LIBEXECDIR}/isaaccapture/media_bridge_livekit_rtp")
else()
    message(STATUS "LiveKit: Go not found; send-only backend. Install Go and reconfigure to enable receive.")
endif()
