# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(umi_gripper_tests test_umi_gripper.cpp)
target_link_libraries(umi_gripper_tests PRIVATE Catch2::Catch2WithMain umi_gripper::core)
catch_discover_tests(umi_gripper_tests ADD_TAGS_AS_LABELS)
