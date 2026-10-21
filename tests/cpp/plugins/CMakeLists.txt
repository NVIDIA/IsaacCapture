# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(plugin_utils)

if(TARGET avatar_plugin_core)
    add_subdirectory(sharpa_avatar)
endif()

# These plugin tests are Linux only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(sharpa_avatar/integration)
    add_subdirectory(spacemouse)
    add_subdirectory(gamepad)
    add_subdirectory(camera_synthetic)
endif()

if(BUILD_PLUGIN_OGLO)
    add_subdirectory(oglo_tactile)
endif()

if(TARGET isaac::realhand_ffg_glove)
    add_subdirectory(realhand_ffg_glove)
endif()

# Defined on Linux whether or not the Manus SDK is present (see src/plugins/manus_calibration/CMakeLists.txt).
if(TARGET manus_calibration_core)
    add_subdirectory(manus_calibration)
endif()

if(BUILD_PLUGIN_OMNIGLOVE)
    add_subdirectory(omniglove)
endif()

if(TARGET jmex_plugin_core)
    add_subdirectory(jmex)
endif()

# The camera plugins for real cameras: each is defined where its build option is on and its SDK
# was found, and their tests share camera_support.
if(TARGET camera_zed_core OR TARGET camera_oak_core)
    add_subdirectory(camera_support)
endif()
if(TARGET camera_zed_core)
    add_subdirectory(camera_zed)
endif()
if(TARGET camera_oak_core)
    add_subdirectory(camera_oak)
endif()

if(TARGET Teleop::remote_plugin_session)
    add_subdirectory(remote_device_bridge)
endif()

if(TARGET Teleop::remote_device_bridge_server)
    add_subdirectory(remote_device_bridge_server)
endif()

if(BUILD_PLUGIN_POSE_PROVIDER)
    add_subdirectory(pose_provider)
endif()
