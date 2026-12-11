# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_v4l2_plugin
    main.cpp
)

target_link_libraries(camera_v4l2_plugin PRIVATE
    camera_v4l2::camera_v4l2_core
    camera::camera
)

add_custom_command(TARGET camera_v4l2_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMERA_V4L2_PLUGIN_MANIFEST}" "$<TARGET_FILE_DIR:camera_v4l2_plugin>/plugin.yaml"
    COMMENT "Putting the camera_v4l2 plugin's manifest next to its executable")

install(TARGETS camera_v4l2_plugin RUNTIME DESTINATION plugins/camera_v4l2)
