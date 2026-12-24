// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "kavana_plugin.hpp"

#include <deviceio_session/deviceio_session.hpp>
#include <kavana_plugin/fk.hpp>
#include <kavana_plugin/hold.hpp>
#include <oxr/oxr_session.hpp>
#include <oxr_utils/oxr_time.hpp>
#include <plugin_utils/hand_injector.hpp>
#include <plugin_utils/plugin_device_status_publisher.hpp>
#include <plugin_utils/wrist_pose_source.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace plugins
{
namespace kavana
{

struct OpenXrOutputConfig
{
    //! KAVANA_WRIST_SOURCE, KAVANA_AIM_TO_WRIST_LEFT / _RIGHT.
    plugin_utils::WristSourceConfig wrist;
    //! --plugin-root-id; empty: no device status.
    std::string plugin_root_id;
};

//! KAVANA_WRIST_SOURCE (auto, hand_tracking or controller; default auto) and KAVANA_AIM_TO_WRIST_LEFT / _RIGHT
//! (px,py,pz,qx,qy,qz,qw; default identity: no band is strapped to a controller).
plugin_utils::WristSourceConfig wrist_config_from_environment();

//! The OpenXR side: one HandInjector per configured hand, placed on the headset's wrist, with the holds of
//! decide_hold(), and the plugin's device status. Everything runs on the caller's thread.
class OpenXrOutput
{
public:
    OpenXrOutput(const OpenXrOutputConfig& config, KavanaPlugin& plugin);
    ~OpenXrOutput();
    OpenXrOutput(const OpenXrOutput&) = delete;
    OpenXrOutput& operator=(const OpenXrOutput&) = delete;

    //! One tick: pump the DeviceIO session, then push each hand at `now_ns` (CLOCK_MONOTONIC).
    void update(std::int64_t now_ns);
    //! Publishes /hand/left and /hand/right when their status changed (and as the publisher's heartbeat).
    void publish_status(std::int64_t now_ns);

private:
    struct Side
    {
        Hand* hand = nullptr; //!< nullptr: no band on this side
        std::unique_ptr<plugin_utils::HandInjector> injector;
        std::optional<std::int64_t> fk_angles_ns; //!< the angles `joints` was computed from
        std::optional<std::int64_t> shape_waiting_ns; //!< since when newer angles wait for a new wrist pose
        std::optional<std::int64_t> slot_retry_ns; //!< OpenXR refused this hand: when to ask again
        XrPosef wrist_pose{ { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f } }; //!< the last one pushed
        HandJoints joints{};
        HandHold hold = HandHold::Released;
        bool wrist_tracked = false;
        std::optional<bool> wrist_valid; //!< for logging changes; nullopt before the first query
    };

    void push(std::size_t index, Side& side, std::int64_t now_ns, XrTime time);
    plugin_utils::PluginDeviceStatusEntry status_of(std::size_t index, const Side& side) const;

    KavanaPlugin& plugin_;
    std::shared_ptr<core::OpenXRSession> session_;
    std::unique_ptr<core::DeviceIOSession> deviceio_;
    std::optional<core::XrTimeConverter> time_converter_;
    std::unique_ptr<plugin_utils::WristPoseSource> wrists_;
    std::unique_ptr<plugin_utils::PluginDeviceStatusPublisher> status_;
    std::array<Side, 2> sides_;
};

} // namespace kavana
} // namespace plugins
