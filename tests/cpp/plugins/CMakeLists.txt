# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(plugin_utils)

if(TARGET avatar_plugin_core)
    add_subdirectory(sharpa_avatar)
endif()

# The SpaceMouse and gamepad plugins (and their core libraries) are Linux only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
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
