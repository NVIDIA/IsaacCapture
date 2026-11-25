# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CUVSLAM_ROOT is the C++ SDK directory that build_cuvslam.sh unpacks.
pose_engine_add(CUVSLAM
    TARGET pose_provider::pose_engine_cuvslam
    DISTRIBUTION user-built-only
    SCRIPT src/plugins/pose_provider/engines/cuvslam/build_cuvslam.sh
    INCLUDE_DIRS include
    HEADERS include/cuvslam/cuvslam2.h
    LIBRARIES bin/libcuvslam.so
)

set(CUVSLAM_CUDA_LIBRARY_DIR "" CACHE PATH
    "Directory of the CUDA runtime, cuBLAS, cuSOLVER and cuSPARSE libraries that libcuvslam.so needs; empty uses the \
CUDA toolkit's")

if(POSE_ENGINE_CUVSLAM)
    find_package(Threads REQUIRED)

    set(cuda_dir "${CUVSLAM_CUDA_LIBRARY_DIR}")
    if(NOT cuda_dir)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(cuda_dir "${CUDAToolkit_LIBRARY_DIR}")
        endif()
    endif()
    # libcuvslam.so searches only /usr/local/cuda/lib64 and LD_LIBRARY_PATH for these. Linking them into the executable
    # as well, kept by --no-as-needed, puts their directory in its RUNPATH; the loader then reuses them for
    # libcuvslam.so.
    set(cuda_libraries "")
    foreach(name cudart cublas cusolver cusparse)
        set(found "")
        if(cuda_dir)
            file(GLOB found "${cuda_dir}/lib${name}.so.*")
            list(FILTER found INCLUDE REGEX "/lib${name}\\.so\\.[0-9]+$") # The soname, such as libcudart.so.13.
        endif()
        if(NOT found)
            message(FATAL_ERROR "POSE_ENGINE_CUVSLAM is ON, but no lib${name}.so.<major> was found in '${cuda_dir}'. "
                                "Install the CUDA toolkit of the cuVSLAM SDK's CUDA major version, or set "
                                "CUVSLAM_CUDA_LIBRARY_DIR to a directory holding those libraries.")
        endif()
        list(GET found 0 library)
        list(APPEND cuda_libraries "${library}")
    endforeach()

    add_library(pose_engine_cuvslam STATIC
        cuvslam_calibration.cpp
        cuvslam_calibration.hpp
        cuvslam_engine.cpp
        cuvslam_engine.hpp
        inc/pose_engine_cuvslam/cuvslam_trust.hpp
    )

    target_include_directories(pose_engine_cuvslam
        INTERFACE
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
        PRIVATE
            ${POSE_ENGINE_CUVSLAM_INCLUDE_DIRS}
    )

    target_link_libraries(pose_engine_cuvslam
        PUBLIC
            pose_provider::pose_engine_api
        PRIVATE
            ${POSE_ENGINE_CUVSLAM_LIBRARIES}
            ${cuda_libraries}
            Threads::Threads
    )

    target_link_options(pose_engine_cuvslam
        INTERFACE
            "LINKER:--no-as-needed"
    )

    add_library(pose_provider::pose_engine_cuvslam ALIAS pose_engine_cuvslam)
endif()
