# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

add_executable(remote_plugin_session_tests
    test_bridge_limits.cpp
    test_clock_offset_estimator.cpp
    test_remote_address.cpp
    test_remote_plugin_session.cpp
    test_tcp_transport.cpp
    test_wire_codec.cpp
)

target_link_libraries(remote_plugin_session_tests PRIVATE
    Teleop::remote_plugin_session
    Threads::Threads
    Catch2::Catch2WithMain
)

catch_discover_tests(remote_plugin_session_tests ADD_TAGS_AS_LABELS)

# The synthetic sender (built with the session library) refuses a value it cannot run with before it connects, so
# no bridge is needed.
foreach(bad_arg
    "--rate-hz=0" "--rate-hz=2000000000" "--rate-hz=12abc" "--schema-rate-hz=1001"
    "--schema-bytes=-1" "--schema-bytes=99999999999" "--duration-s=nan" "--duration-s=-1" "--duration-s=1e400")
    string(MAKE_C_IDENTIFIER "${bad_arg}" test_suffix)
    add_test(NAME remote_hand_sender_synthetic_rejects${test_suffix}
        COMMAND remote_hand_sender_synthetic --remote=127.0.0.1:9 ${bad_arg})
    string(REGEX REPLACE "=.*" "" flag "${bad_arg}")
    set_tests_properties(remote_hand_sender_synthetic_rejects${test_suffix} PROPERTIES
        LABELS remote_device_bridge
        # Its usage error, which parse_args throws before the sender prints "connecting to". It reaches stderr only
        # when no log socket is inherited; the log file goes to the build tree.
        PASS_REGULAR_EXPRESSION "${flag} must be"
        ENVIRONMENT "ISAACCAPTURE_LOG_DIR=${CMAKE_CURRENT_BINARY_DIR}/logs;ISAACCAPTURE_LOG_SOCKET="
    )
endforeach()
