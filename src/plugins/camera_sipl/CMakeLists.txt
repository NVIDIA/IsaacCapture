# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping camera_sipl plugin (Linux only)")
    return()
endif()

# SIPL is a Jetson's: its headers come with the Jetson SIPL API, NvSci's with them, and the
# libraries with the board's software.
set(CAMERA_SIPL_ROOT "/usr/src/jetson_sipl_api/sipl" CACHE PATH "Where the Jetson SIPL API is")
set(_jetson_library_dirs /usr/lib/aarch64-linux-gnu/nvidia /usr/lib/aarch64-linux-gnu/tegra)
find_path(CAMERA_SIPL_INCLUDE_DIR NvSIPLCamera.hpp
    PATHS ${CAMERA_SIPL_ROOT}/include
    DOC "Where the Jetson SIPL API's headers are"
)
find_path(CAMERA_SIPL_QUERY_INCLUDE_DIR NvSIPLCameraQuery.hpp
    PATHS ${CAMERA_SIPL_ROOT}/include/query/include
    DOC "Where the Jetson SIPL API's query headers are"
)
find_path(CAMERA_SIPL_NVSCI_INCLUDE_DIR nvscibuf.h
    PATHS ${CAMERA_SIPL_ROOT}/include/nvsci
    DOC "Where the NvSci headers are"
)
find_path(CAMERA_JETSON_INCLUDE_DIR nvbufsurface.h
    PATHS /usr/src/jetson_multimedia_api/include ${CAMERA_SIPL_ROOT}/include
    DOC "Where the board's nvbufsurface.h is"
)
find_library(CAMERA_SIPL_LIBRARY nvsipl PATHS ${_jetson_library_dirs})
find_library(CAMERA_SIPL_QUERY_LIBRARY nvsipl_query PATHS ${_jetson_library_dirs})
find_library(CAMERA_SIPL_NVSCIBUF_LIBRARY NAMES nvscibuf libnvscibuf.so.1 PATHS ${_jetson_library_dirs})
find_library(CAMERA_SIPL_NVSCISYNC_LIBRARY NAMES nvscisync libnvscisync.so.1 PATHS ${_jetson_library_dirs})
find_library(CAMERA_SIPL_BUFFER_NVSCI_LIBRARY NAMES nvbufsurface_nvsci libnvbufsurface_nvsci.so.1.0.0 PATHS ${_jetson_library_dirs})
find_library(CAMERA_SIPL_BUFFER_LIBRARY NAMES nvbufsurface libnvbufsurface.so.1.0.0 PATHS ${_jetson_library_dirs})
foreach(_needed CAMERA_SIPL_INCLUDE_DIR CAMERA_SIPL_QUERY_INCLUDE_DIR CAMERA_SIPL_NVSCI_INCLUDE_DIR CAMERA_JETSON_INCLUDE_DIR
                CAMERA_SIPL_LIBRARY CAMERA_SIPL_QUERY_LIBRARY CAMERA_SIPL_NVSCIBUF_LIBRARY CAMERA_SIPL_NVSCISYNC_LIBRARY
                CAMERA_SIPL_BUFFER_NVSCI_LIBRARY CAMERA_SIPL_BUFFER_LIBRARY)
    if(NOT ${_needed})
        message(WARNING "Skipping camera_sipl plugin: SIPL was not found (${_needed}). It builds on a Jetson with the Jetson SIPL API installed.")
        return()
    endif()
endforeach()
# The camera library has dmabuf memory, which the plugin publishes in, only with CUDA.
if(NOT CUDAToolkit_FOUND)
    message(WARNING "Skipping camera_sipl plugin: the CUDA Toolkit, which the camera library needs for dmabuf memory, was not found.")
    return()
endif()

set(CAMERA_SIPL_PLUGIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")

add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md DESTINATION plugins/camera_sipl)
