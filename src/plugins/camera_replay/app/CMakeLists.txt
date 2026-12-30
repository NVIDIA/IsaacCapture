# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_replay_plugin
    main.cpp
)

target_link_libraries(camera_replay_plugin PRIVATE
    camera_replay::camera_replay_core
    camera::camera
)

add_custom_command(TARGET camera_replay_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMERA_REPLAY_PLUGIN_MANIFEST}" "$<TARGET_FILE_DIR:camera_replay_plugin>/plugin.yaml"
    COMMENT "Putting the camera_replay plugin's manifest next to its executable")

install(TARGETS camera_replay_plugin RUNTIME DESTINATION plugins/camera_replay)
