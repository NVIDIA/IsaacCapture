# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)
add_executable(media_codec_wait_tests watchdog.cpp)
target_include_directories(media_codec_wait_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(media_codec_wait_tests PRIVATE Catch2::Catch2WithMain Threads::Threads)
add_test(NAME media_codec_wait COMMAND media_codec_wait_tests)
# The viz sanitizer job selects the CTest unit label but builds only viz targets.
set_tests_properties(media_codec_wait PROPERTIES LABELS media_codec TIMEOUT 15)
