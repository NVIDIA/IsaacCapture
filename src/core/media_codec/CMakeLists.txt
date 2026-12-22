# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A camera-only build needs no codec target or CUDA language initialization.
if(NOT BUILD_MEDIA_CODEC_ENCODER AND NOT BUILD_MEDIA_CODEC_DECODER)
    return()
endif()

if(BUILD_MEDIA_CODEC_ENCODER)
    string(TOUPPER "${MEDIA_CODEC_ENCODER_BACKEND}" _media_codec_encoder_backend)
    if(_media_codec_encoder_backend STREQUAL "AUTO")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
            set(_media_codec_encoder_backend V4L2)
        else()
            set(_media_codec_encoder_backend NVENC)
        endif()
    endif()
    if(NOT _media_codec_encoder_backend MATCHES "^(NVENC|V4L2)$")
        message(FATAL_ERROR "MEDIA_CODEC_ENCODER_BACKEND must be AUTO, NVENC or V4L2")
    endif()
    message(STATUS "Media codec encoder backend: ${_media_codec_encoder_backend}")
    if(_media_codec_encoder_backend STREQUAL "V4L2")
        if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
            message(FATAL_ERROR "The V4L2 encoder requires a Jetson target and matching JetPack SDK")
        endif()
    endif()
endif()
if(BUILD_MEDIA_CODEC_DECODER)
    string(TOUPPER "${MEDIA_CODEC_DECODER_BACKEND}" _media_codec_decoder_backend)
    if(_media_codec_decoder_backend STREQUAL "AUTO")
        set(_media_codec_decoder_backend NVDEC)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
            # R38's V4L2 wrapper can hold the first picture until more input arrives.
            # Look for the target driver, excluding unversioned SDK link stubs.
            find_file(_media_cuvid_runtime libnvcuvid.so.1
                PATHS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/nvidia"
                      "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/tegra"
                      "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
                NO_DEFAULT_PATH NO_CACHE)
            if(NOT _media_cuvid_runtime)
                set(_media_codec_decoder_backend V4L2)
            endif()
        endif()
    endif()
    if(NOT _media_codec_decoder_backend MATCHES "^(NVDEC|V4L2)$")
        message(FATAL_ERROR "MEDIA_CODEC_DECODER_BACKEND must be AUTO, NVDEC or V4L2")
    endif()
    if(_media_codec_decoder_backend STREQUAL "V4L2" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        message(FATAL_ERROR "The V4L2 decoder requires a Jetson target and matching JetPack SDK")
    endif()
    message(STATUS "Media codec decoder backend: ${_media_codec_decoder_backend}")
endif()
if((BUILD_MEDIA_CODEC_ENCODER AND _media_codec_encoder_backend STREQUAL "V4L2") OR
   (BUILD_MEDIA_CODEC_DECODER AND _media_codec_decoder_backend STREQUAL "V4L2"))
    add_subdirectory(cpp/v4l2_mmapi)
endif()
if((BUILD_MEDIA_CODEC_DECODER AND _media_codec_decoder_backend STREQUAL "NVDEC") OR
   (BUILD_MEDIA_CODEC_ENCODER AND _media_codec_encoder_backend STREQUAL "NVENC"))
    add_subdirectory(cpp/sdk)
endif()
add_subdirectory(cpp)
