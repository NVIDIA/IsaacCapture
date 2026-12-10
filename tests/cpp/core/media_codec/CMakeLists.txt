# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_codec_roundtrip_test main.cpp)
target_link_libraries(media_codec_roundtrip_test PRIVATE media_codec::encoder media_codec::decoder media_profiling::video)
add_test(NAME media_codec_roundtrip COMMAND media_codec_roundtrip_test)
