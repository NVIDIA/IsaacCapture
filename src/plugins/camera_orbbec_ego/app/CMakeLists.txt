# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(camera_orbbec_ego_plugin main.cpp)
target_link_libraries(camera_orbbec_ego_plugin PRIVATE camera_orbbec_ego::camera_orbbec_ego_core)
add_custom_command(TARGET camera_orbbec_ego_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMERA_ORBBEC_EGO_MANIFEST}"
            "$<TARGET_FILE_DIR:camera_orbbec_ego_plugin>/plugin.yaml")
install(TARGETS camera_orbbec_ego_plugin RUNTIME DESTINATION plugins/camera_orbbec_ego COMPONENT camera_orbbec_ego)
