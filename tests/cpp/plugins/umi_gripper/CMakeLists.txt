# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(umi_gripper_tests test_umi_gripper.cpp)
target_link_libraries(umi_gripper_tests PRIVATE Catch2::Catch2WithMain umi_gripper::core)
catch_discover_tests(umi_gripper_tests ADD_TAGS_AS_LABELS)

# A non-UMI port makes device discovery fail if argument validation runs too late.
foreach(radius IN ITEMS 0 -1 nan inf 1001)
    add_test(NAME UMI_rejects_radius_${radius}
        COMMAND umi_gripper_plugin calibrate --config=unused.yaml --port=/dev/null --gear-radius-mm=${radius})
    set_tests_properties(UMI_rejects_radius_${radius} PROPERTIES
        LABELS "umi;unit"
        ENVIRONMENT "ISAACCAPTURE_LOGGING=off"
        PASS_REGULAR_EXPRESSION "Gear radius must be"
    )
endforeach()
