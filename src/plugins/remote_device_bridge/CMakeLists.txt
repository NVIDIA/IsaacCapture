# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# transport::transport_tcp is POSIX-only and not built on Windows.
if(WIN32)
    return()
endif()

add_subdirectory(session)
