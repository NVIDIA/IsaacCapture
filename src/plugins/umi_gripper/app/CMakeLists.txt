# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(umi_gripper_plugin main.cpp calibrate.cpp calibrate.hpp)
target_link_libraries(umi_gripper_plugin PRIVATE
    umi_gripper::umi_gripper_core
    Teleop::plugin_utils
    isaacteleop_schema
)
install(TARGETS umi_gripper_plugin RUNTIME DESTINATION plugins/umi_gripper)

if(TARGET python_package)
    set(_bundle_dir "${CMAKE_BINARY_DIR}/python_package/$<CONFIG>/isaaccapture/plugins/umi_gripper")
    set_property(TARGET umi_gripper_plugin APPEND PROPERTY LINK_DEPENDS "${UMI_GRIPPER_MANIFEST}")
    add_custom_command(TARGET umi_gripper_plugin POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_bundle_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:umi_gripper_plugin>" "${UMI_GRIPPER_MANIFEST}" "${_bundle_dir}/"
        VERBATIM)
    add_dependencies(python_package umi_gripper_plugin)
endif()
