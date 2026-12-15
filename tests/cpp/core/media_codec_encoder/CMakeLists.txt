# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(media_codec_encoder_test main.cpp)
target_link_libraries(media_codec_encoder_test PRIVATE media_codec::encoder media_codec::decoder CUDA::cudart)
add_test(NAME media_codec_encoder COMMAND media_codec_encoder_test)
set_tests_properties(media_codec_encoder PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 90)
