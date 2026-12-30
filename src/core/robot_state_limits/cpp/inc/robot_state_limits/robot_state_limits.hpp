// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace core
{

//! Limits apply to the data field of each MCAP Schema or Message, excluding framing.
constexpr size_t kMaxRobotSchemaBytes = 1u << 20;
constexpr size_t kMaxRobotRecordBytes = 1u << 20;

} // namespace core
