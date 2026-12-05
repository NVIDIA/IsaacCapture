// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Stand-in for the SDK-backed ManusTracker (src/plugins/manus/core), so the real manus_hand_plugin main() can be built
// and run without the MANUS SDK or a glove. Only what main() uses exists here, and only for the setup the tests run
// (--datasets=human, no --plugin-root-id): construction requests the session and both hand channels through the
// factory, and update() pulls, then pushes one hand sample per side outside any try block, as the real
// inject_hand_data() does while a glove skeleton is current.

#include <log_bridge/logger.hpp>
#include <openxr/openxr.h>
#include <pusherio/plugin_session.hpp>

#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace plugins::manus
{

struct ManusPluginConfig
{
    std::string app_name = "ManusHandPlugin";
    std::optional<std::string> monitoring_plugin_root_id;
    std::string left_calibration_file;
    std::string right_calibration_file;
    // The real defaults (kLeftHandOffset, kRightHandOffset), which go to the bridge in HELLO.
    XrPosef left_aim_to_wrist = { { -0.744f, -0.445f, -0.282f, 0.411f }, { -0.072f, -0.001f, -0.003f } };
    XrPosef right_aim_to_wrist = { { -0.744f, 0.445f, 0.282f, 0.411f }, { 0.072f, -0.001f, -0.003f } };
    bool human = true;
    bool sensors = true;
    bool haptic = true;
};

class ManusTracker
{
public:
    static ManusTracker& instance(const ManusPluginConfig& config, const core::PluginSessionFactory& factory)
    {
        static ManusTracker tracker(config, factory);
        return tracker;
    }

    static ManusTracker& instance(const ManusPluginConfig&)
    {
        throw std::logic_error("the stand-in ManusTracker has no local OpenXR session");
    }

    void update()
    {
        if (!m_session)
        {
            return;
        }
        m_session->pull_channel().update();
        if (m_left && m_right)
        {
            std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> joints{};
            m_left->push(joints.data(), m_sample_time_ns);
            m_right->push(joints.data(), m_sample_time_ns);
            m_sample_time_ns += 11'111'111;
        }
    }

private:
    ManusTracker(const ManusPluginConfig& config, const core::PluginSessionFactory& factory)
    {
        auto logger = isaaccapture::Logger::get("isaaccapture.plugins.manus.stand_in");
        try
        {
            core::WristTrackingSourceConfig wrist;
            wrist.left_aim_to_wrist = config.left_aim_to_wrist;
            wrist.right_aim_to_wrist = config.right_aim_to_wrist;
            m_session = factory(
                core::PluginSessionRequirements{
                    .schema_push = config.sensors || config.monitoring_plugin_root_id.has_value(),
                    .hand_tracking_push = config.human,
                    .wrist_tracking_pull = config.human ? std::optional(wrist) : std::nullopt },
                {});
            if (config.human)
            {
                m_left = m_session->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
                m_right = m_session->create_hand_tracking_push_channel(XR_HAND_RIGHT_EXT);
            }
        }
        catch (const std::exception& e)
        {
            logger->warn("Plugin session initialization failed: {}", e.what());
            m_left.reset();
            m_right.reset();
            m_session.reset();
            logger->warn(
                "Continuing in unmanaged Manus-only mode (no hand injection, sensor push, or session positioning).");
        }
    }

    ~ManusTracker() = default;

    std::unique_ptr<core::IPluginSession> m_session; // declared first: destroyed after the channels
    std::unique_ptr<core::IHandTrackingPushChannel> m_left;
    std::unique_ptr<core::IHandTrackingPushChannel> m_right;
    int64_t m_sample_time_ns = 1'000'000'000;
};

} // namespace plugins::manus
