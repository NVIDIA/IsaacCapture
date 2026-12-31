# SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Keep the executable away from any active OpenXR runtime if validation regresses.
set(ENV{XR_RUNTIME_JSON} "${CMAKE_CURRENT_BINARY_DIR}/omniglove-unavailable-runtime.json")

function(expect_usage_error expected)
    execute_process(
        COMMAND "${PLUGIN}" ${ARGN}
        RESULT_VARIABLE result
        ERROR_VARIABLE error
        TIMEOUT 5
    )
    string(FIND "${error}" "${expected}" diagnostic)
    if(NOT result STREQUAL "2" OR diagnostic EQUAL -1)
        message(FATAL_ERROR "Expected usage error for ${ARGN}. Exit: ${result}. Stderr: ${error}")
    endif()
endfunction()

expect_usage_error("Usage error: expected --check-tactile-left=<path>"
    --check-tactile-left left.json)
expect_usage_error("Usage error: expected --left-tactile-config=<path>"
    --left-tactile-config left.json)
expect_usage_error("Usage error: expected --right-tactile-config=<path>"
    --right-tactile-config=)
expect_usage_error("Usage error: expected --check-tactile-right=<path>"
    --check-tactile-right=)
expect_usage_error("Usage error: unknown argument '--tactile-unknown'"
    --check-tactile-left=nonexistent.json --tactile-unknown)
