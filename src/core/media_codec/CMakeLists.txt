# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Standalone consumers can enable these without building any transport plugin.
option(BUILD_MEDIA_CODEC_ENCODER "Build shared camera-frame encoders" OFF)
option(BUILD_MEDIA_CODEC_DECODER "Build shared H.264 decoder" OFF)
if(BUILD_MEDIA_CODEC_ENCODER)
    add_subdirectory(encoder)
endif()
if(BUILD_MEDIA_CODEC_DECODER)
    add_subdirectory(decoder)
endif()
