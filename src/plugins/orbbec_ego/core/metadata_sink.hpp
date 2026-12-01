// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/ego_camera/ego_camera.hpp"

#include <functional>

namespace plugins::ego
{
std::unique_ptr<IMetadataSink> make_schema_metadata_sink(const std::vector<StreamConfig>& streams,
                                                         const std::string& prefix,
                                                         const std::string& plugin_root_id,
                                                         const std::function<bool()>& stop_requested);
} // namespace plugins::ego
