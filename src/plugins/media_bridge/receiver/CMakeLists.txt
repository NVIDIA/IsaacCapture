# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(media_bridge_receiver main.cpp receiver.cpp)
target_link_libraries(media_bridge_receiver PRIVATE media_bridge::settings media_codec::media_codec camera::camera log_bridge::log_bridge_core)
target_link_libraries(media_bridge_receiver PRIVATE CUDA::cudart)
add_custom_command(TARGET media_bridge_receiver POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml" "$<TARGET_FILE_DIR:media_bridge_receiver>/plugin.yaml")
install(TARGETS media_bridge_receiver RUNTIME DESTINATION plugins/media_bridge_receiver)
install(FILES plugin.yaml DESTINATION plugins/media_bridge_receiver)
