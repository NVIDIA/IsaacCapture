# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(suite interaction hud retarget_reference upright demo_upright)
    add_test(NAME dayanglove_contact_${suite}
        COMMAND uv run --python ${ISAAC_TELEOP_PYTHON_VERSION} pytest
            -c ${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml -q test_${suite}.py
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
