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
    # What the tests of the camera plugins share. Headers only.
    add_subdirectory(camera_support)
    add_subdirectory(camera_synthetic)
    add_subdirectory(camera_v4l2)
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

# Skipped with the plugin: off Linux, or on an arch with no RevoHuman C SDK release.
if(BUILD_PLUGIN_REVOHUMAN AND TARGET revohuman_plugin::revohuman_core)
    add_subdirectory(revohuman)
endif()

# The camera plugins for real cameras: each is defined where its build option is on and its SDK
# was found.
if(TARGET camera_zed_core)
    add_subdirectory(camera_zed)
endif()
if(TARGET camera_oak_core)
    add_subdirectory(camera_oak)
endif()
if(TARGET camera_argus_core)
    add_subdirectory(camera_argus)
endif()
if(TARGET camera_sipl_core)
    add_subdirectory(camera_sipl)
endif()
# The replay camera plugin plays files: defined where its build option is on. The cases that
# need no decoder are an executable of their own, which runs without the NVIDIA driver.
if(TARGET camera_replay_core)
    add_subdirectory(camera_replay_recording)
    add_subdirectory(camera_replay)
endif()

if(TARGET Teleop::remote_plugin_session)
    add_subdirectory(remote_device_bridge)
    add_subdirectory(remote_device_bridge_server)
    # The MANUS app over a stand-in tracker: needs neither the MANUS SDK nor a glove.
    add_subdirectory(manus_remote)
endif()

if(BUILD_PLUGIN_POSE_PROVIDER)
    add_subdirectory(pose_provider)
endif()

if(TARGET media_bridge_receiver AND BUILD_MEDIA_TRANSPORT_TCP)
    add_subdirectory(media_bridge_settings)
    add_subdirectory(media_bridge_receiver)
endif()
