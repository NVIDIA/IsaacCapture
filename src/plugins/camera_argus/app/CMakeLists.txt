# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_argus_plugin
    main.cpp
)

target_link_libraries(camera_argus_plugin PRIVATE
    camera_argus::camera_argus_core
    camera::camera
)

add_custom_command(TARGET camera_argus_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMERA_ARGUS_PLUGIN_MANIFEST}" "$<TARGET_FILE_DIR:camera_argus_plugin>/plugin.yaml"
    COMMENT "Putting the camera_argus plugin's manifest next to its executable")

install(TARGETS camera_argus_plugin RUNTIME DESTINATION plugins/camera_argus)
