# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(core)

if(BUILD_PYTHON_BINDINGS AND NOT SKBUILD)
    add_subdirectory(packaging)
endif()

if(BUILD_EXAMPLES AND BUILD_PYTHON_BINDINGS)
    add_subdirectory(examples/teleop)
endif()

if(TARGET Teleop::remote_plugin_session)
    add_subdirectory(plugins/remote_device_bridge)
endif()

if(BUILD_EXAMPLE_TELEOP_ROS2)
    add_subdirectory(examples/teleop_ros2)
endif()

if(BUILD_VIZ AND BUILD_PYTHON_BINDINGS)
    add_subdirectory(viz)
endif()

if(BUILD_EXAMPLES AND BUILD_VIZ)
    add_subdirectory(examples)
endif()

if(BUILD_EXAMPLES AND BUILD_PYTHON_BINDINGS AND BUILD_PLUGIN_REALHAND_FFG_GLOVE)
    add_subdirectory(examples/realhand_ffg_glove)
endif()

if(BUILD_EXAMPLES AND BUILD_PYTHON_BINDINGS AND BUILD_EXAMPLE_REALHAND_P7)
    add_subdirectory(examples/realhand_p7)
endif()

if(BUILD_EXAMPLES AND BUILD_PYTHON_BINDINGS AND BUILD_EXAMPLE_REALHAND_HANDS)
    add_subdirectory(examples/realhand_hands)
endif()

if(BUILD_EXAMPLES AND BUILD_PYTHON_BINDINGS)
    add_subdirectory(examples/teleop_keyboard)
    add_subdirectory(examples/agentic_remote)
endif()

if(BUILD_EXAMPLES AND BUILD_PYTHON_BINDINGS)
    add_subdirectory(examples/robot_state)
    add_subdirectory(examples/template_agent)
endif()
