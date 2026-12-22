# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)
add_library(media_transport_tcp STATIC tcp.cpp)
target_link_libraries(media_transport_tcp PRIVATE media_transport::contract transport::transport_tcp Threads::Threads)
