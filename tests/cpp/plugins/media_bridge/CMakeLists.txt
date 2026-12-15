# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_bridge_settings_test main.cpp)
target_link_libraries(media_bridge_settings_test PRIVATE media_bridge::settings)
add_test(NAME media_bridge_settings COMMAND media_bridge_settings_test)
