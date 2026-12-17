# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_sipl_plugin
    main.cpp
)

target_link_libraries(camera_sipl_plugin PRIVATE
    camera_sipl::camera_sipl_core
    camera::camera
)

add_custom_command(TARGET camera_sipl_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMERA_SIPL_PLUGIN_MANIFEST}" "$<TARGET_FILE_DIR:camera_sipl_plugin>/plugin.yaml"
    COMMENT "Putting the camera_sipl plugin's manifest next to its executable")

install(TARGETS camera_sipl_plugin RUNTIME DESTINATION plugins/camera_sipl)
