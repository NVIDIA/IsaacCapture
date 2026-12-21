# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

add_library(camera_orbbec_ego_core STATIC
    inc/camera_orbbec_ego/ego_backend.hpp
    inc/camera_orbbec_ego/stereo_pairs.hpp
    ego_backend.cpp
    calibration.cpp
    controls.cpp
    device.cpp
    device.hpp
)
target_include_directories(camera_orbbec_ego_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)
target_link_libraries(camera_orbbec_ego_core
    PUBLIC camera::camera
    PRIVATE ob::OrbbecSDK glm::glm yaml-cpp::yaml-cpp log_bridge::log_bridge_core Threads::Threads
)

# Some libyuv builds install the declaration but omit JPEG support.
find_path(ORBBEC_EGO_LIBYUV_INCLUDE_DIR libyuv/convert.h)
find_library(ORBBEC_EGO_LIBYUV_LIBRARY NAMES yuv)
unset(ORBBEC_EGO_HAS_LIBYUV CACHE)
if(ORBBEC_EGO_LIBYUV_INCLUDE_DIR AND ORBBEC_EGO_LIBYUV_LIBRARY)
    set(CMAKE_REQUIRED_INCLUDES "${ORBBEC_EGO_LIBYUV_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES "${ORBBEC_EGO_LIBYUV_LIBRARY}")
    check_cxx_source_compiles([=[
        #include <libyuv/convert.h>
        int main() {
            auto volatile decode = &libyuv::MJPGToNV12;
            return !decode;
        }
    ]=] ORBBEC_EGO_HAS_LIBYUV)
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(ORBBEC_EGO_HAS_LIBYUV)
        target_include_directories(camera_orbbec_ego_core SYSTEM PRIVATE "${ORBBEC_EGO_LIBYUV_INCLUDE_DIR}")
        target_link_libraries(camera_orbbec_ego_core PRIVATE "${ORBBEC_EGO_LIBYUV_LIBRARY}")
        target_compile_definitions(camera_orbbec_ego_core PUBLIC ORBBEC_EGO_HAS_LIBYUV)
    endif()
endif()

# A host-only camera must still start without the CUDA shared libraries.
if(TARGET CUDA::nvjpeg_static AND TARGET CUDA::nppicc_static AND TARGET CUDA::nppc_static
   AND TARGET CUDA::cudart_static AND TARGET CUDA::culibos)
    set(CMAKE_REQUIRED_LIBRARIES CUDA::nvjpeg_static CUDA::nppicc_static CUDA::cudart_static)
    unset(ORBBEC_EGO_HAS_NVJPEG CACHE)
    check_cxx_source_compiles([=[
        #include <nvjpeg.h>
        #include <nppi_color_conversion.h>
        int main() {
            auto volatile decode = &nvjpegDecodeJpeg;
            auto volatile convert = &nppiYCbCr422ToYCbCr420_8u_P3P2R_Ctx;
            return !decode || !convert;
        }
    ]=] ORBBEC_EGO_HAS_NVJPEG)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(ORBBEC_EGO_HAS_NVJPEG)
        target_sources(camera_orbbec_ego_core PRIVATE gpu_decoder.cpp inc/camera_orbbec_ego/gpu_decoder.hpp)
        target_link_libraries(camera_orbbec_ego_core PRIVATE CUDA::nvjpeg_static CUDA::nppicc_static CUDA::cudart_static)
        target_compile_definitions(camera_orbbec_ego_core PUBLIC ORBBEC_EGO_HAS_NVJPEG)
    endif()
endif()
add_library(camera_orbbec_ego::camera_orbbec_ego_core ALIAS camera_orbbec_ego_core)
