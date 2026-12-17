# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_bridge_receiver_test main.cpp settings.cpp
    "${PROJECT_SOURCE_DIR}/src/plugins/media_bridge/sender/settings.cpp"
    "${PROJECT_SOURCE_DIR}/src/plugins/media_bridge/receiver/receiver.cpp")
target_link_libraries(media_bridge_receiver_test PRIVATE media_transport::media_transport
    media_codec::media_codec camera::camera log_bridge::log_bridge_core CUDA::cudart Catch2::Catch2WithMain camera_plugin_test_support)
target_include_directories(media_bridge_receiver_test PRIVATE "${PROJECT_SOURCE_DIR}/src/plugins")
target_link_libraries(media_bridge_receiver_test PRIVATE yaml-cpp::yaml-cpp)
add_test(NAME media_bridge_settings COMMAND media_bridge_receiver_test "[settings]")
add_test(NAME media_bridge_receiver COMMAND media_bridge_receiver_test "~[settings]")
set_tests_properties(media_bridge_receiver PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 90)

if(TARGET media_bridge_sender AND TARGET camera_synthetic_plugin)
    target_compile_definitions(media_bridge_receiver_test PRIVATE
        MEDIA_BRIDGE_SENDER_EXECUTABLE="$<TARGET_FILE:media_bridge_sender>"
        MEDIA_BRIDGE_RECEIVER_EXECUTABLE="$<TARGET_FILE:media_bridge_receiver>"
        CAMERA_SYNTHETIC_EXECUTABLE="$<TARGET_FILE:camera_synthetic_plugin>")
    add_dependencies(media_bridge_receiver_test media_bridge_sender media_bridge_receiver camera_synthetic_plugin)
endif()
