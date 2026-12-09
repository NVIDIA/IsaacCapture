// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

namespace plugins::ego
{
struct StreamConfig;

namespace detail
{
void validate_stereo_streams(const std::vector<StreamConfig>& streams);
void validate_frame_outputs(const std::vector<StreamConfig>& streams);
}
} // namespace plugins::ego
