# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(PkgConfig REQUIRED)
pkg_check_modules(AVCODEC REQUIRED IMPORTED_TARGET libavcodec libavutil libswscale)
add_library(media_bridge_decode STATIC encoded_decoder.cpp)
add_library(media_bridge::decode ALIAS media_bridge_decode)
set_target_properties(media_bridge_decode PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(media_bridge_decode INTERFACE inc)
target_link_libraries(media_bridge_decode PUBLIC media_transport::native media_bridge::timing PRIVATE PkgConfig::AVCODEC)
if(MEDIA_BRIDGE_GPU)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(media_bridge_decode PRIVATE MEDIA_BRIDGE_GPU=1)
    target_link_libraries(media_bridge_decode PRIVATE CUDA::cudart CUDA::cuda_driver)
endif()
