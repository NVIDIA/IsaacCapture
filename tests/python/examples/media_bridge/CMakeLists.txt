# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
if(TARGET media_bridge_receiver)
add_test(NAME media_bridge_stereo COMMAND uv run --python ${ISAAC_TELEOP_PYTHON_VERSION} pytest -v --tb=short test_stereo.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(media_bridge_stereo PROPERTIES LABELS "unit"
    ENVIRONMENT "MEDIA_BRIDGE_RECEIVER_TEST=$<TARGET_FILE:media_bridge_receiver>")
endif()

if(TARGET media_bridge_sender AND TARGET camera_synthetic_plugin AND MEDIA_BRIDGE_SOFTWARE_ENCODER)
    find_program(MEDIA_BRIDGE_FFPROBE ffprobe)
    if(MEDIA_BRIDGE_FFPROBE)
        add_test(NAME media_bridge_software_encoder
            COMMAND ${CMAKE_COMMAND} -E env
                "MEDIA_BRIDGE_SENDER_TEST=$<TARGET_FILE:media_bridge_sender>"
                "MEDIA_BRIDGE_SYNTHETIC_TEST=$<TARGET_FILE:camera_synthetic_plugin>"
                uv run --python ${ISAAC_TELEOP_PYTHON_VERSION} pytest -v --tb=short test_software_encoder.py
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(media_bridge_software_encoder PROPERTIES LABELS "integration")
    endif()
endif()

add_test(NAME media_bridge_latency_native
    COMMAND uv run --python ${ISAAC_TELEOP_PYTHON_VERSION} pytest -v --tb=short test_latency_native.py
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(media_bridge_latency_native PROPERTIES LABELS "unit")
if(MEDIA_BRIDGE_GPU)
    add_test(NAME media_bridge_gpu_native
        COMMAND uv run --python ${ISAAC_TELEOP_PYTHON_VERSION} pytest -v --tb=short test_gpu_native.py
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(media_bridge_gpu_native PROPERTIES LABELS "integration;gpu")
endif()
