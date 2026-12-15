# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
add_library(media_codec_encode STATIC encoder.cpp pixel_converter.cu)
add_library(media_codec::encoder ALIAS media_codec_encode)
set_target_properties(media_codec_encode PROPERTIES POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
    MEDIA_CODEC_BACKEND "${_media_codec_encoder_backend}")
target_compile_features(media_codec_encode PUBLIC cxx_std_20)
target_include_directories(media_codec_encode INTERFACE inc)
target_link_libraries(media_codec_encode PUBLIC camera::camera media_codec::types
    PRIVATE log_bridge::log_bridge_core CUDA::cudart)
if(_media_codec_encoder_backend STREQUAL "V4L2")
    target_sources(media_codec_encode PRIVATE v4l2_encoder.cpp video_metadata.cpp)
    target_compile_definitions(media_codec_encode PRIVATE MEDIA_CODEC_ENCODER_V4L2=1)
    target_link_libraries(media_codec_encode PRIVATE media_bridge::v4l2_mmapi)
else()
    target_sources(media_codec_encode PRIVATE nvenc_encoder.cpp)
    target_link_libraries(media_codec_encode PRIVATE media_codec::sdk CUDA::cuda_driver ${CMAKE_DL_LIBS})
endif()
