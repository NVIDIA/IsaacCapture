# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_bridge_receiver_test main.cpp
    "${PROJECT_SOURCE_DIR}/src/plugins/media_bridge/receiver/receiver.cpp")
target_link_libraries(media_bridge_receiver_test PRIVATE media_transport::media_transport
    media_codec::media_codec camera::camera log_bridge::log_bridge_core CUDA::cudart)
add_test(NAME media_bridge_receiver COMMAND media_bridge_receiver_test)
set_tests_properties(media_bridge_receiver PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 30)
