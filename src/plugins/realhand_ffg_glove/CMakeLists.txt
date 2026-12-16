# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping RealHand FFG Glove plugin: Linux only")
    return()
endif()

add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md
    DESTINATION plugins/realhand_ffg_glove
    COMPONENT realhand_ffg_glove
)
