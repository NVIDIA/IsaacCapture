# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "Skipping camera_orbbec_ego (Linux only)")
    return()
endif()

set(ORBBEC_SDK_ROOT "$ENV{ORBBEC_SDK_ROOT}" CACHE PATH "OrbbecSDK v2 EGO package root")
if(ORBBEC_SDK_ROOT)
    set(OrbbecSDK_DIR "${ORBBEC_SDK_ROOT}/lib")
    find_package(OrbbecSDK CONFIG QUIET PATHS "${OrbbecSDK_DIR}" NO_DEFAULT_PATH)
else()
    find_package(OrbbecSDK CONFIG QUIET)
endif()
if(NOT TARGET ob::OrbbecSDK)
    message(WARNING "Skipping camera_orbbec_ego: set ORBBEC_SDK_ROOT to the extracted OrbbecSDK v2 EGO package")
    return()
endif()

# The general SDK can have the same package name but lack the EGO sensors and calibration API.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES ob::OrbbecSDK)
unset(ORBBEC_SDK_HAS_EGO CACHE)
check_cxx_source_compiles([=[
    #include <libobsensor/ObSensor.hpp>
    int main() {
        return OB_SENSOR_COLOR_LEFT == OB_SENSOR_COLOR_RIGHT ||
               OB_RAW_DATA_ALIGN_CALIB_YAML == OB_RAW_DATA_IMU_CALIB_YAML;
    }
]=] ORBBEC_SDK_HAS_EGO)
unset(CMAKE_REQUIRED_LIBRARIES)
if(NOT ORBBEC_SDK_HAS_EGO)
    message(WARNING "Skipping camera_orbbec_ego: the selected SDK lacks EGO support")
    return()
endif()

set(CAMERA_ORBBEC_EGO_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/plugin.yaml")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
add_subdirectory(core)
add_subdirectory(app)
install(FILES plugin.yaml README.md DESTINATION plugins/camera_orbbec_ego COMPONENT camera_orbbec_ego)
