# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(settings)
if(BUILD_PLUGIN_MEDIA_BRIDGE_SENDER)
    add_subdirectory(sender)
endif()
if(BUILD_PLUGIN_MEDIA_BRIDGE_RECEIVER)
    add_subdirectory(receiver)
endif()
