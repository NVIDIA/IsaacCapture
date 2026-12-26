# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

include(${CMAKE_SOURCE_DIR}/cmake/InstallPythonExample.cmake)
install_python_example(DESTINATION examples/tactile)

# install(DIRECTORY) preserves the source symlink, but the installed example
# has no checkout of the hand oracle. Ship the standalone model in its place.
set(tactile_package python/isaaccapture_examples/tactile)
file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/${tactile_package}/hand_model.py" hand_model)
install(FILES "${hand_model}" DESTINATION examples/tactile/${tactile_package})
