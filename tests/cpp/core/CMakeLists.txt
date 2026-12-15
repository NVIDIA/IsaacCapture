# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(oxr)
endif()

add_subdirectory(schema)
add_subdirectory(mcap)
add_subdirectory(deviceio_trackers)
add_subdirectory(replay_deviceio_session)
add_subdirectory(live_trackers)
add_subdirectory(tracker_metadata)
add_subdirectory(log_bridge)
if(NOT WIN32)
    add_subdirectory(posix_utils)
    add_subdirectory(timesync)
endif()
add_subdirectory(plugin_manager)
add_subdirectory(pusherio)

# The camera interface is built on Linux only
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(camera)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(transport/tcp)
endif()

if(BUILD_OVXR_CAMERA_QUADS)
    add_subdirectory(ovxr_pip_layer)
endif()

if(TARGET media_transport::media_transport)
    add_subdirectory(media_transport)
endif()

if(TARGET media_codec::decoder)
    add_subdirectory(media_codec)
    if(TARGET media_codec::encoder)
        get_target_property(_codec_backend media_codec::encoder MEDIA_CODEC_BACKEND)
        if(_codec_backend STREQUAL "NVENC")
            add_subdirectory(media_codec_encoder)
        endif()
    endif()
endif()
