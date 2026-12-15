// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <media_bridge/settings.hpp>

#include <csignal>

namespace plugins::media_bridge
{
void run_receiver(const Settings& settings, const volatile std::sig_atomic_t& stopped);
}
