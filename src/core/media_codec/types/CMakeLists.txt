# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(media_codec_types INTERFACE)
add_library(media_codec::types ALIAS media_codec_types)
target_include_directories(media_codec_types INTERFACE inc)
target_link_libraries(media_codec_types INTERFACE camera::camera)
