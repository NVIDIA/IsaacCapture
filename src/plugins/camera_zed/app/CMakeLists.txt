# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_zed_plugin
    main.cpp
)

target_link_libraries(camera_zed_plugin PRIVATE
    camera_zed::camera_zed_core
    camera::camera
)

add_custom_command(TARGET camera_zed_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMERA_ZED_PLUGIN_MANIFEST}" "$<TARGET_FILE_DIR:camera_zed_plugin>/plugin.yaml"
    COMMENT "Putting the camera_zed plugin's manifest next to its executable")

install(TARGETS camera_zed_plugin RUNTIME DESTINATION plugins/camera_zed)
