# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(realhand_ffg_glove_core STATIC
    realhand_ffg_glove_plugin.cpp
    realhand_ffg_glove_reader.cpp
    realhand_ffg_glove_skeleton.cpp
    realhand_ffg_glove_protocol.cpp
    realhand_ffg_glove_serial.cpp
)

target_include_directories(realhand_ffg_glove_core
    INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)
target_link_libraries(realhand_ffg_glove_core
    PUBLIC
        Teleop::plugin_utils
    PRIVATE
        oxr::oxr_core
        isaacteleop_schema
        yaml-cpp::yaml-cpp
)
add_library(isaac::realhand_ffg_glove ALIAS realhand_ffg_glove_core)
