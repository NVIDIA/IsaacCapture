# SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
# SPDX-License-Identifier: Apache-2.0

# Kavana band hands: EMG from a Mudra Ultimate band per hand through the Kavana C SDK, turned into hand joint angles.

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping kavana plugin (Linux only)")
    return()
endif()

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    message(STATUS "Skipping kavana plugin (x86_64 only, not ${CMAKE_SYSTEM_PROCESSOR})")
    return()
endif()

include(FetchContent)

# ------------------------------------------------------------------------------
# Kavana C SDK (libkavana.so, kavana.h)
# ------------------------------------------------------------------------------
# TODO(release): pin the Kavana C SDK release here, as revohuman does, and download it when KAVANA_SDK_ROOT is empty:
#   set(_kavana_sdk_version "0.1.0")
#   set(_kavana_sdk_sha256 "<sha256 of kavana-c-sdk-<version>-linux-x86_64.tar.gz>")
#   URL "<release URL>/kavana-c-sdk-${_kavana_sdk_version}-linux-x86_64.tar.gz"
set(KAVANA_SDK_ROOT "" CACHE PATH "Kavana C SDK root (include/kavana.h, lib/libkavana.so, lib/cmake/kavana)")

if(NOT KAVANA_SDK_ROOT)
    message(FATAL_ERROR
        "BUILD_PLUGIN_KAVANA needs KAVANA_SDK_ROOT: there is no Kavana C SDK release to download yet.\n"
        "Unpack kavana-c-sdk-<version>-linux-x86_64.tar.gz and pass -DKAVANA_SDK_ROOT=<its directory>.")
endif()
if(NOT IS_DIRECTORY "${KAVANA_SDK_ROOT}")
    message(FATAL_ERROR "KAVANA_SDK_ROOT does not exist: ${KAVANA_SDK_ROOT}")
endif()
get_filename_component(_kavana_sdk_dir "${KAVANA_SDK_ROOT}" ABSOLUTE)
if(NOT EXISTS "${_kavana_sdk_dir}/include/kavana.h" OR NOT EXISTS "${_kavana_sdk_dir}/lib/libkavana.so")
    message(FATAL_ERROR "Kavana C SDK at ${_kavana_sdk_dir} is incomplete: it needs include/kavana.h and "
                        "lib/libkavana.so. Set KAVANA_SDK_ROOT to an unpacked kavana-c-sdk package.")
endif()

# Never reuse a cached package path: the headers and the library must come from KAVANA_SDK_ROOT.
unset(kavana_DIR CACHE)
find_package(kavana 0.1 REQUIRED CONFIG PATHS "${_kavana_sdk_dir}" NO_DEFAULT_PATH)
message(STATUS "Kavana C SDK: ${_kavana_sdk_dir}")

# ------------------------------------------------------------------------------
# ONNX Runtime (Microsoft's prebuilt CPU release), for trained models
# ------------------------------------------------------------------------------
set(_kavana_ort_version "1.32.0")
set(_kavana_ort_sha256 "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503")

set(KAVANA_ONNXRUNTIME_ROOT "" CACHE PATH
    "Optional ONNX Runtime root (include/, lib/libonnxruntime.so); if empty, CMake downloads the pinned release")
if(KAVANA_ONNXRUNTIME_ROOT)
    get_filename_component(_kavana_ort_dir "${KAVANA_ONNXRUNTIME_ROOT}" ABSOLUTE)
else()
    FetchContent_Declare(kavana_onnxruntime
        URL "https://github.com/microsoft/onnxruntime/releases/download/v${_kavana_ort_version}/onnxruntime-linux-x64-${_kavana_ort_version}.tgz"
        URL_HASH "SHA256=${_kavana_ort_sha256}"
    )
    # The release has no top-level CMakeLists.txt, so this only downloads, checks and extracts it. Its own
    # lib/cmake config points at an include/onnxruntime directory the package does not have, hence the target below.
    FetchContent_MakeAvailable(kavana_onnxruntime)
    set(_kavana_ort_dir "${kavana_onnxruntime_SOURCE_DIR}")
endif()
if(NOT EXISTS "${_kavana_ort_dir}/include/onnxruntime_cxx_api.h" OR NOT EXISTS "${_kavana_ort_dir}/lib/libonnxruntime.so")
    message(FATAL_ERROR "ONNX Runtime at ${_kavana_ort_dir} is incomplete: it needs include/onnxruntime_cxx_api.h and "
                        "lib/libonnxruntime.so. Clear KAVANA_ONNXRUNTIME_ROOT to download the pinned release.")
endif()
message(STATUS "Kavana ONNX Runtime: ${_kavana_ort_dir}")

add_library(kavana_plugin::onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(kavana_plugin::onnxruntime PROPERTIES
    IMPORTED_LOCATION "${_kavana_ort_dir}/lib/libonnxruntime.so"
    INTERFACE_INCLUDE_DIRECTORIES "${_kavana_ort_dir}/include")

# ------------------------------------------------------------------------------
# nlohmann/json, for the model sidecars (reused when another plugin already fetched it)
# ------------------------------------------------------------------------------
if(NOT TARGET nlohmann_json::nlohmann_json)
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
        GIT_SHALLOW TRUE
    )
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    isaac_teleop_third_party_scope_begin()
    FetchContent_MakeAvailable(nlohmann_json)
    isaac_teleop_third_party_scope_end()
endif()

add_subdirectory(core)
add_subdirectory(app)

install(FILES plugin.yaml README.md DESTINATION plugins/kavana COMPONENT kavana)
