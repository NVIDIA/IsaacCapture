# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(JETSON_MMAPI_ROOT /usr/src/jetson_multimedia_api CACHE PATH "Jetson Multimedia API")
set(_sources)
foreach(_class NvBuffer NvElement NvElementProfiler NvLogging NvV4l2Element NvV4l2ElementPlane NvVideoEncoder NvVideoDecoder)
    list(APPEND _sources "${JETSON_MMAPI_ROOT}/samples/common/classes/${_class}.cpp")
endforeach()
add_library(media_bridge_v4l2_mmapi STATIC ${_sources})
target_include_directories(media_bridge_v4l2_mmapi SYSTEM PUBLIC "${JETSON_MMAPI_ROOT}/include")
find_library(_nvv4l2 nvv4l2 HINTS /usr/lib/aarch64-linux-gnu/nvidia /usr/lib/aarch64-linux-gnu/tegra REQUIRED)
find_library(_nvbufsurface nvbufsurface HINTS /usr/lib/aarch64-linux-gnu/nvidia /usr/lib/aarch64-linux-gnu/tegra REQUIRED)
find_package(Threads REQUIRED)
# JetPack 7 MMAPI encoder sources include CUDA headers even for the V4L2 path.
find_package(CUDAToolkit REQUIRED)
target_link_libraries(media_bridge_v4l2_mmapi PRIVATE CUDA::cudart)
target_link_libraries(media_bridge_v4l2_mmapi PUBLIC ${_nvv4l2} ${_nvbufsurface} Threads::Threads)
add_library(media_bridge::v4l2_mmapi ALIAS media_bridge_v4l2_mmapi)
