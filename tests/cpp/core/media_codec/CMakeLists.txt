# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(media_codec_tests decoder.cpp)
if(BUILD_MEDIA_CODEC_ENCODER)
    target_sources(media_codec_tests PRIVATE encoder.cpp)
endif()
target_link_libraries(media_codec_tests PRIVATE media_codec::media_codec CUDA::cudart Catch2::Catch2WithMain)
add_test(NAME media_codec COMMAND media_codec_tests)
set_tests_properties(media_codec PROPERTIES LABELS gpu TIMEOUT 120)
