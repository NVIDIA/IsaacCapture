# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(media_transport_capabilities_mock MODULE plugin.cpp)
target_link_libraries(media_transport_capabilities_mock PRIVATE media_transport::native)
