# SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
# SPDX-License-Identifier: Apache-2.0

add_executable(kavana_core_tests
    sidecar_json.hpp
    test_filtfilt.cpp
    test_fk.cpp
    test_log_text.cpp
    test_models.cpp
    test_preprocess.cpp
    test_ring_hold.cpp
    test_sidecar.cpp
    test_smoothing.cpp
)

target_link_libraries(kavana_core_tests
    PRIVATE
        Catch2::Catch2WithMain
        kavana_plugin::kavana_core
)

catch_discover_tests(kavana_core_tests TEST_PREFIX "kavana_" ADD_TAGS_AS_LABELS)
