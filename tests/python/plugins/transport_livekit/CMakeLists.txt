# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
if(TARGET media_bridge_setup_network)
add_test(
    NAME livekit_network_setup
    COMMAND ${CMAKE_COMMAND} -E env "MEDIA_BRIDGE_SETUP_NETWORK=$<TARGET_FILE:media_bridge_setup_network>" uv run --python ${ISAAC_TELEOP_PYTHON_VERSION} pytest -v --tb=short test_setup.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
set_tests_properties(livekit_network_setup PROPERTIES LABELS "unit")
endif()
