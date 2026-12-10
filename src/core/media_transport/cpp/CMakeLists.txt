# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(media_transport_native STATIC plugin.cpp messages.cpp streams.cpp)
set_target_properties(media_transport_native PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(media_transport_native PUBLIC cxx_std_20)
target_include_directories(media_transport_native INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>)
target_link_libraries(media_transport_native PRIVATE ${CMAKE_DL_LIBS})
add_library(media_transport::native ALIAS media_transport_native)
