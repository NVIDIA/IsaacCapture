# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(mcap_record_replay)
if(NOT BUILD_VIZ)
    return()
endif()

add_subdirectory(televiz_cameras)
add_subdirectory(deviceio_live_view)
add_subdirectory(manus_calibration)
add_subdirectory(soma_body_publisher)
add_subdirectory(soma_hand_publisher)
add_subdirectory(jmex)
add_subdirectory(televiz)
