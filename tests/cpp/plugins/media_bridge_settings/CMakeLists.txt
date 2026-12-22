# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(media_bridge_settings_test main.cpp receiver.cpp
    "${PROJECT_SOURCE_DIR}/src/plugins/media_bridge/receiver/settings.cpp"
    "${PROJECT_SOURCE_DIR}/src/plugins/media_bridge/sender/settings.cpp")
target_link_libraries(media_bridge_settings_test PRIVATE
    media_transport::media_transport camera::camera yaml-cpp::yaml-cpp Catch2::Catch2WithMain)
target_include_directories(media_bridge_settings_test PRIVATE "${PROJECT_SOURCE_DIR}/src/plugins")
add_test(NAME media_bridge_settings COMMAND media_bridge_settings_test)
