# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(PkgConfig REQUIRED)
pkg_check_modules(AVCODEC REQUIRED IMPORTED_TARGET libavcodec libavutil libswscale)
add_library(media_codec_decode STATIC encoded_decoder.cpp)
add_library(media_codec::decoder ALIAS media_codec_decode)
target_compile_features(media_codec_decode PUBLIC cxx_std_20)
set_target_properties(media_codec_decode PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(media_codec_decode INTERFACE inc)
target_link_libraries(media_codec_decode PUBLIC media_transport::native media_profiling::video PRIVATE PkgConfig::AVCODEC)
