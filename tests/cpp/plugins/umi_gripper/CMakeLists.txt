# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(umi_gripper_tests test_umi_gripper.cpp)
target_link_libraries(umi_gripper_tests PRIVATE Catch2::Catch2WithMain umi_gripper::umi_gripper_core)
catch_discover_tests(umi_gripper_tests ADD_TAGS_AS_LABELS)

# Valid calibration arguments reach discovery, where /dev/null fails without touching hardware.
function(umi_cli_test name expected)
    add_test(NAME UMI_${name}
        COMMAND umi_gripper_plugin --config=unused.yaml --port=/dev/null ${ARGN})
    set_tests_properties(UMI_${name} PROPERTIES
        LABELS "umi;unit"
        ENVIRONMENT "ISAACCAPTURE_LOGGING=off"
        PASS_REGULAR_EXPRESSION "${expected}"
    )
endfunction()

umi_cli_test(help_after_calibrate "umi_gripper_plugin .*--config=PATH" calibrate --help)
umi_cli_test(help_before_options "umi_gripper_plugin .*--config=PATH" --help --gear-radius-mm=0)
umi_cli_test(help_after_options "umi_gripper_plugin .*--config=PATH" --gear-radius-mm=0 --help)

foreach(radius IN ITEMS 0 -1 nan inf 1001)
    umi_cli_test(rejects_radius_${radius} "Gear radius must be .*gear_radius=.*${radius}" calibrate --gear-radius-mm=${radius})
endforeach()
umi_cli_test(rejects_malformed_radius "--gear-radius-mm value '26mm'" calibrate --gear-radius-mm=26mm)

umi_cli_test(radius_before_calibrate "/dev/null: cannot .*USB interface" --gear-radius-mm=24 calibrate)
umi_cli_test(radius_after_calibrate "/dev/null: cannot .*USB interface" calibrate --gear-radius-mm=24)
umi_cli_test(rejects_invalid_radius_before_calibrate "Gear radius must be" --gear-radius-mm=nan calibrate)
umi_cli_test(rejects_radius_in_streaming "--gear-radius-mm requires calibrate" --gear-radius-mm=26)

umi_cli_test(serial_before_calibrate "/dev/null: cannot .*USB interface" --gripper-serial=0102030405060708 calibrate)
umi_cli_test(serial_after_calibrate "/dev/null: cannot .*USB interface" calibrate --gripper-serial=0102030405060708)
umi_cli_test(rejects_serial_in_streaming "--gripper-serial requires calibrate" --gripper-serial=0102030405060708)
