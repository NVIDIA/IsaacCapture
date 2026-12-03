// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>

namespace remote_plugin_session
{

//! Largest schema sample the runtime takes: 32 KiB pushed fine up to 720 Hz; >= 40 KiB fails with -2 after a few
//! pushes and the runtime then drops the client's IPC.
constexpr size_t kDefaultMaxSchemaBytes = 32 * 1024;

//! Either peer sends a HEARTBEAT after this long without sending anything else.
constexpr std::chrono::milliseconds kHeartbeatPeriod{ 500 };
//! Either peer closes the connection after this long without receiving any frame.
constexpr std::chrono::milliseconds kPeerTimeout{ 3000 };

//! The refusal text for the client when a schema channel with this sample size exceeds the bridge cap.
inline std::optional<std::string> schema_cap_error(const std::string& collection_id, size_t sample_bytes, size_t cap_bytes)
{
    if (sample_bytes <= cap_bytes)
    {
        return std::nullopt;
    }
    return "schema '" + collection_id + "' sample size " + std::to_string(sample_bytes) + " bytes exceeds bridge cap " +
           std::to_string(cap_bytes) + " bytes; channel refused";
}

} // namespace remote_plugin_session
