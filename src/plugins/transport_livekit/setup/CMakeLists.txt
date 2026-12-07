# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(OpenSSL REQUIRED)
add_executable(media_bridge_setup_network main.cpp)
target_compile_features(media_bridge_setup_network PRIVATE cxx_std_20)
target_link_libraries(media_bridge_setup_network PRIVATE OpenSSL::Crypto)
