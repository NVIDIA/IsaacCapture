# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(schema)
add_subdirectory(retargeting_engine)
add_subdirectory(teleop_session_manager)
add_subdirectory(ovxr_session_manager)

if(BUILD_PYTHON_BINDINGS)
    add_subdirectory(deviceio_trackers)
    add_subdirectory(cloudxr)
    # Needs `import isaaccapture`, and drives the C++ half through the emitter
    # built under tests/cpp/core/log_bridge.
    add_subdirectory(logging_config)
    # Reads from the camera plugin bundled into the package: Linux, with plugins built.
    if(TARGET camera_py AND TARGET camera_synthetic_plugin)
        add_subdirectory(camera)
    endif()
    add_subdirectory(remote_link)
    add_subdirectory(remote_session)
    add_subdirectory(robot_state)
    add_subdirectory(teleop_session_server)
endif()
