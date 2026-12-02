// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/ego_camera/ego_camera.hpp"

#include <functional>

namespace core
{
class OpenXRSession;
}

namespace plugins::ego
{
std::unique_ptr<IMetadataSink> make_schema_metadata_sink(std::shared_ptr<core::OpenXRSession> session,
                                                         const std::vector<StreamConfig>& streams,
                                                         const std::string& prefix);
std::unique_ptr<IMetadataSink> make_device_status_sink(std::shared_ptr<core::OpenXRSession> session,
                                                       const std::string& plugin_root_id);
std::unique_ptr<IMetadataSink> compose_metadata_sinks(std::vector<std::unique_ptr<IMetadataSink>> sinks);
std::unique_ptr<IMetadataSink> attach_device_status_sink(
    std::unique_ptr<IMetadataSink> schema_sink,
    const std::function<std::unique_ptr<IMetadataSink>()>& create_status_sink);
} // namespace plugins::ego
