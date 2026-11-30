# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

include(${CMAKE_SOURCE_DIR}/cmake/InstallPythonExample.cmake)
install_python_example(DESTINATION examples/template_agent)

# install_python_example() takes *.py and *.md only; the robot app reads this file.
install(FILES python/isaaccapture_examples/template_agent/arm.toml
    DESTINATION examples/template_agent/python/isaaccapture_examples/template_agent
)
