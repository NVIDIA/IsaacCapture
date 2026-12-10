# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_subdirectory(mock)
add_subdirectory(capabilities)
add_subdirectory(loader)
add_test(NAME media_transport_native_lifetime COMMAND media_transport_loader_test $<TARGET_FILE:media_transport_mock> "${CMAKE_CURRENT_BINARY_DIR}/destroyed.txt" $<TARGET_FILE:media_transport_capabilities_mock>)
add_subdirectory(messages)
if(TARGET media_transport::providers AND TARGET media_codec::encoder AND MEDIA_BRIDGE_SOFTWARE_ENCODER)
    add_subdirectory(tcp)
endif()
if(TARGET media_transport::providers)
    add_subdirectory(streams)
endif()
