# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(CUDAToolkit REQUIRED)
find_package(SDL2 REQUIRED CONFIG)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
add_executable(media_bridge_camera_viewer main.cpp gpu_display.cpp)
target_link_libraries(media_bridge_camera_viewer PRIVATE camera::camera log_bridge::log_bridge_core CUDA::cudart SDL2::SDL2 OpenGL::GL GLEW::GLEW)
