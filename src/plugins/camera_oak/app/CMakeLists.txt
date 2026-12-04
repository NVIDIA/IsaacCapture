# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_oak_plugin
    main.cpp
)

target_link_libraries(camera_oak_plugin PRIVATE
    camera_oak::camera_oak_core
    camera::camera
)

add_custom_command(TARGET camera_oak_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMERA_OAK_PLUGIN_MANIFEST}" "$<TARGET_FILE_DIR:camera_oak_plugin>/plugin.yaml"
    COMMENT "Putting the camera_oak plugin's manifest next to its executable")

install(TARGETS camera_oak_plugin RUNTIME DESTINATION plugins/camera_oak)
