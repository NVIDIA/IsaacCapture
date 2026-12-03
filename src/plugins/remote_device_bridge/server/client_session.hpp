// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/remote_device_bridge/bridge_server.hpp"

#include <remote_plugin_session/transport.hpp>

#include <atomic>
#include <cstdint>
#include <memory>

namespace remote_device_bridge::detail
{

//! WRIST_SAMPLEs per second, each for both hands, while the client's pull channel is open and HELLO declared a wrist
//! source.
constexpr int kWristRateHz = 90;

//! Runs one client to completion in the forked child; false after a fatal error.
bool serve_client(std::unique_ptr<remote_plugin_session::ITransport> transport,
                  uint32_t client_id,
                  const BridgeOptions& options,
                  const SessionFactory& session_factory,
                  HandOwners& hand_owners,
                  const SampleCsv* csv,
                  const std::atomic<bool>& stop);

} // namespace remote_device_bridge::detail
