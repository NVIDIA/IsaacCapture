# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Standalone consumers can enable these without building any transport plugin.
option(BUILD_MEDIA_CODEC_ENCODER "Build shared camera-frame encoders" OFF)
option(BUILD_MEDIA_CODEC_DECODER "Build shared H.264 decoder" OFF)
# Define backend choices before either the standalone or example entry point.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(_media_v4l2_default ON)
else()
    set(_media_v4l2_default OFF)
endif()
option(MEDIA_BRIDGE_V4L2 "Build the Jetson Multimedia API V4L2 encoder" ${_media_v4l2_default})
option(MEDIA_BRIDGE_SOFTWARE_ENCODER "Build the FFmpeg/libx264 software encoder" OFF)
if(BUILD_MEDIA_CODEC_ENCODER)
    add_subdirectory(encoder)
endif()
if(BUILD_MEDIA_CODEC_DECODER)
    add_subdirectory(decoder)
endif()
