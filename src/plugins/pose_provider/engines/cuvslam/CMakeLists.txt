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

# The settings and trust rules need no SDK, so every build defines them and pose_provider_tests checks them.
add_subdirectory(trust)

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
    # libcuvslam.so. Each is the one soname of its library among libcuvslam.so's strings: their majors can differ.
    list(GET POSE_ENGINE_CUVSLAM_LIBRARIES 0 cuvslam_library)
    file(STRINGS "${cuvslam_library}" needed REGEX "^lib(cudart|cublas|cusolver|cusparse)\\.so\\.[0-9]+$")
    list(REMOVE_DUPLICATES needed)
    set(cuda_libraries "")
    foreach(name cudart cublas cusolver cusparse)
        set(soname ${needed})
        list(FILTER soname INCLUDE REGEX "^lib${name}\\.")
        list(LENGTH soname count)
        if(NOT count EQUAL 1)
            message(FATAL_ERROR "POSE_ENGINE_CUVSLAM is ON, but '${cuvslam_library}' names ${count} lib${name}.so.<major> "
                                "sonames, not one.")
        endif()
        if(NOT cuda_dir OR NOT EXISTS "${cuda_dir}/${soname}")
            message(FATAL_ERROR "POSE_ENGINE_CUVSLAM is ON, but ${soname}, which libcuvslam.so names, is not in "
                                "'${cuda_dir}'. Install a CUDA toolkit that has it, or set CUVSLAM_CUDA_LIBRARY_DIR to "
                                "a directory holding it.")
        endif()
        list(APPEND cuda_libraries "${cuda_dir}/${soname}")
    endforeach()

    add_library(pose_engine_cuvslam STATIC
        cuvslam_calibration.cpp
        cuvslam_calibration.hpp
        cuvslam_engine.cpp
        cuvslam_engine.hpp
    )

    target_include_directories(pose_engine_cuvslam
        PRIVATE
            ${POSE_ENGINE_CUVSLAM_INCLUDE_DIRS}
    )

    target_link_libraries(pose_engine_cuvslam
        PUBLIC
            pose_provider::pose_engine_api
        PRIVATE
            ${POSE_ENGINE_CUVSLAM_LIBRARIES}
            ${cuda_libraries}
            pose_provider::pose_engine_cuvslam_trust
            Threads::Threads
    )

    target_link_options(pose_engine_cuvslam
        INTERFACE
            "LINKER:--no-as-needed"
    )

    add_library(pose_provider::pose_engine_cuvslam ALIAS pose_engine_cuvslam)
endif()
