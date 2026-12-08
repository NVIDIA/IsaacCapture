# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_bridge_run main.cpp)
target_compile_features(media_bridge_run PRIVATE cxx_std_20)
target_link_libraries(media_bridge_run PRIVATE log_bridge::log_bridge_core)
