# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The real manus_hand_plugin main() over a stand-in ManusTracker (stand_in/), so its --remote exit paths run without
# the MANUS SDK or a glove.
add_executable(manus_hand_plugin_stand_in
    ${CMAKE_SOURCE_DIR}/src/plugins/manus/app/main.cpp
)
target_include_directories(manus_hand_plugin_stand_in BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/stand_in)
target_compile_definitions(manus_hand_plugin_stand_in PRIVATE MANUS_HAVE_REMOTE_PLUGIN_SESSION)
target_link_libraries(manus_hand_plugin_stand_in PRIVATE
    Teleop::remote_plugin_session
    log_bridge::log_bridge_core
)

add_executable(manus_remote_tests
    test_manus_remote_exit.cpp
)
target_compile_definitions(manus_remote_tests PRIVATE
    MANUS_STAND_IN_PATH="$<TARGET_FILE:manus_hand_plugin_stand_in>"
)
target_link_libraries(manus_remote_tests PRIVATE
    Teleop::remote_plugin_session
    Catch2::Catch2WithMain
)
add_dependencies(manus_remote_tests manus_hand_plugin_stand_in)

# The stand-in is no plugin, and the test bakes in a build-tree path: keep both off the venv PATH of a pip build.
set_target_properties(manus_hand_plugin_stand_in manus_remote_tests PROPERTIES ISAACTELEOP_NEEDS_SOURCE_TREE TRUE)

catch_discover_tests(manus_remote_tests ADD_TAGS_AS_LABELS)
