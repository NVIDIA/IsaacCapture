# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ==============================================================================
# Device plugins
# ==============================================================================
# Added only when BUILD_PLUGINS is ON (see src/CMakeLists.txt). Plugins that pull
# a third-party tree in via FetchContent must wrap it in
# isaac_teleop_third_party_scope_begin()/_end() -- this directory inherits the
# project warning set, and a fetched subdirectory would otherwise inherit it too.
# See cmake/CompilerWarnings.cmake.

# Shared plugin utilities, linked by the plugins below.
add_subdirectory(plugin_utils)

add_subdirectory(controller_se3_tracker)
add_subdirectory(vive_se3_tracker)
add_subdirectory(controller_synthetic_hands)
add_subdirectory(generic_3axis_pedal)
add_subdirectory(steering_wheel)
add_subdirectory(spacemouse)
add_subdirectory(gamepad)
add_subdirectory(xsens_full_body)
add_subdirectory(so101_leader)
add_subdirectory(rebot_devarm_leader)
# Before manus: its app links Teleop::remote_plugin_session when the target exists.
if(BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE)
    add_subdirectory(remote_device_bridge)
endif()
add_subdirectory(manus)
add_subdirectory(manus_calibration)
add_subdirectory(haptikos)
add_subdirectory(jmex)
add_subdirectory(camera_synthetic)
add_subdirectory(camera_v4l2)

if(BUILD_PLUGIN_NOITOM_MOCAP)
    add_subdirectory(noitom_mocap)
endif()
if(BUILD_PLUGIN_OAK_CAMERA)
    add_subdirectory(oak)
endif()
if(BUILD_PLUGIN_OGLO)
    add_subdirectory(oglo_tactile)
endif()
# Gated: requires the wuji_sdk C library (set WUJI_SDK_INCLUDE_DIR + lib path).
if(BUILD_PLUGIN_WUJI_GLOVE)
    add_subdirectory(wuji_glove)
endif()
if(BUILD_PLUGIN_OMNIGLOVE)
    add_subdirectory(omniglove)
endif()
# Gated: Linux + Avatar SDK under /opt/avatar-sdk. Missing SDK skips the plugin.
if(BUILD_PLUGIN_SHARPA_AVATAR)
    add_subdirectory(sharpa_avatar)
endif()
# Gated: Linux. Downloads the pinned RevoHuman C SDK release unless REVOHUMAN_SDK_ROOT is set.
if(BUILD_PLUGIN_REVOHUMAN)
    add_subdirectory(revohuman)
endif()
if(BUILD_PLUGIN_REALHAND_FFG_GLOVE)
    add_subdirectory(realhand_ffg_glove)
endif()
# Gated: Linux + the ZED SDK and the CUDA Toolkit. A missing one skips the plugin.
if(BUILD_PLUGIN_CAMERA_ZED)
    add_subdirectory(camera_zed)
endif()
# Gated: Linux + an installed DepthAI 3. A missing one skips the plugin.
if(BUILD_PLUGIN_CAMERA_OAK)
    add_subdirectory(camera_oak)
endif()
# Gated: a Jetson + the Jetson Multimedia API. Without it the plugin is skipped.
if(BUILD_PLUGIN_CAMERA_ARGUS)
    add_subdirectory(camera_argus)
endif()
# Gated: a Jetson + the Jetson SIPL API. Without it the plugin is skipped.
if(BUILD_PLUGIN_CAMERA_SIPL)
    add_subdirectory(camera_sipl)
endif()
# Gated: Linux + the CUDA Toolkit, for the hardware video decoder. Without it the plugin is skipped.
if(BUILD_PLUGIN_CAMERA_REPLAY)
    add_subdirectory(camera_replay)
endif()
if(BUILD_PLUGIN_POSE_PROVIDER)
    add_subdirectory(pose_provider)
endif()

if(BUILD_PLUGIN_MEDIA_BRIDGE_SENDER OR BUILD_PLUGIN_MEDIA_BRIDGE_RECEIVER)
    add_subdirectory(media_bridge)
endif()
