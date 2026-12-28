# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    return()
endif()

set(UMI_GRIPPER_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")
add_subdirectory(core)
add_subdirectory(app)
install(FILES plugin.yaml README.md DESTINATION plugins/umi_gripper)
