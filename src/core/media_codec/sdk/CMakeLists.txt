# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(FetchContent)
# Same NVIDIA SDK archive as camera_streamer; only the codec interface headers are used.
FetchContent_Declare(media_nvcodec
    URL https://edge.urm.nvidia.com/artifactory/sw-holoscan-thirdparty-generic-local/holohub/operators/holohub_nvc_13.0.19.zip
    URL_HASH SHA256=5eb646dec7f36d9b64abfdaf816666207ddc404758189785ba0f45a7e5e5a5a9)
FetchContent_MakeAvailable(media_nvcodec)
add_library(media_codec_sdk INTERFACE)
add_library(media_codec::sdk ALIAS media_codec_sdk)
target_include_directories(media_codec_sdk SYSTEM INTERFACE ${media_nvcodec_SOURCE_DIR})
