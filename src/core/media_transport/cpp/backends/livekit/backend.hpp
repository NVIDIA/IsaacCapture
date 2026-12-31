// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <memory>

namespace core::media_transport
{
class Transport;
class Subscriber;
struct Connection;
std::unique_ptr<Transport> make_livekit_transport();
}
