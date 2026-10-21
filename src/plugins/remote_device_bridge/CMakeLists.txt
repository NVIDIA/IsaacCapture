# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(GNUInstallDirs)

if(NOT TARGET transport::transport_tcp)
    message(STATUS "Skipping remote_device_bridge (needs transport::transport_tcp, Linux only)")
    return()
endif()

add_subdirectory(session)
add_subdirectory(server)
add_subdirectory(app)

install(FILES plugin.yaml
    DESTINATION plugins/remote_device_bridge
)
