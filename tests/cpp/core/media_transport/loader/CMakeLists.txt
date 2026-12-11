# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(media_transport_loader_test main.cpp)
target_link_libraries(media_transport_loader_test PRIVATE media_transport::native)
add_dependencies(media_transport_loader_test media_transport_mock media_transport_capabilities_mock)
if(TARGET media_transport::providers)
    target_link_libraries(media_transport_loader_test PRIVATE media_transport::providers)
    target_compile_definitions(media_transport_loader_test PRIVATE MEDIA_TRANSPORT_TEST_PROVIDER=1)
endif()
