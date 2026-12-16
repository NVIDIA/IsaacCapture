# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(realhand_ffg_protocol_tests test_protocol.cpp)
target_link_libraries(realhand_ffg_protocol_tests PRIVATE Catch2::Catch2WithMain isaac::realhand_ffg_glove)
catch_discover_tests(realhand_ffg_protocol_tests TEST_PREFIX "realhand_ffg_protocol_")
