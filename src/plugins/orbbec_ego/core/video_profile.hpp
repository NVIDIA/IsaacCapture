// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <libobsensor/h/ObTypes.h>
#include <schema/orbbec_ego_camera_generated.h>

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ob
{
class FrameSet;
class VideoFrame;
} // namespace ob

namespace plugins::ego::detail
{

struct VideoProfile
{
    uint32_t width;
    uint32_t height;
    uint32_t fps;
    OBFormat format;

    bool operator==(const VideoProfile&) const = default;
};

using VideoProfiles = std::map<core::OrbbecEgoCameraStream, VideoProfile>;

std::shared_ptr<ob::VideoFrame> matching_video_frame(const ob::FrameSet& frames,
                                                     core::OrbbecEgoCameraStream stream,
                                                     const VideoProfile& expected);

class VideoStartupReadiness
{
public:
    explicit VideoStartupReadiness(const VideoProfiles& profiles);
    void observe(const ob::FrameSet& frames);
    void wait(const std::function<bool()>& cancelled);

private:
    const VideoProfiles profiles_;
    std::vector<bool> seen_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool complete_ = false;
    std::exception_ptr error_;
};

} // namespace plugins::ego::detail
