// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <memory>
#include <string>

namespace core::media_transport
{
class Subscriber;
struct Connection;
std::unique_ptr<Subscriber> make_rtp_subscriber(const Connection&, const std::string&, const std::string&);
}
