# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_program(GO_EXECUTABLE go REQUIRED)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/media_bridge_livekit_rtp
    COMMAND ${CMAKE_COMMAND} -E env GOTOOLCHAIN=local ${GO_EXECUTABLE} build -mod=readonly -trimpath -o ${CMAKE_CURRENT_BINARY_DIR}/media_bridge_livekit_rtp .
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS main.go managed.go go.mod go.sum
    VERBATIM)
add_custom_target(media_bridge_livekit_rtp DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/media_bridge_livekit_rtp)
include(GNUInstallDirs)
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/media_bridge_livekit_rtp DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/isaaccapture)
