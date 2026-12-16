# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(CUDAToolkit REQUIRED)
add_executable(media_codec_decoder_test main.cpp)
target_link_libraries(media_codec_decoder_test PRIVATE media_codec::media_codec CUDA::cudart)
add_test(NAME media_codec_decoder COMMAND media_codec_decoder_test)
set_tests_properties(media_codec_decoder PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 30)
