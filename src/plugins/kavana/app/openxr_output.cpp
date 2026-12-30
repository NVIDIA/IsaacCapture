// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "openxr_output.hpp"

#include <log_bridge/logger.hpp>
#include <oxr_utils/math.hpp>
#include <plugin_utils/wrist_source_config.hpp>

#include <XR_NVX1_device_interface.h>
#include <algorithm>
#include <cstring>
#include <string_view>
#include <system_error>

namespace plugins
{
namespace kavana
{
namespace
{

constexpr XrSpaceLocationFlags kValidFlags =
    XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
constexpr XrSpaceLocationFlags kTrackedFlags =
    XR_SPACE_LOCATION_POSITION_TRACKED_BIT | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;
constexpr XrPosef kIdentity{ { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f } };
//! A hand slot another producer holds is asked for again this often.
constexpr std::int64_t kSlotRetryNs = 3'000'000'000;
constexpr const char* kSideNames[] = { "left", "right" };

std::shared_ptr<spdlog::logger> logger()
{
    return isaaccapture::Logger::get("isaaccapture.plugins.kavana.OpenXrOutput");
}

std::vector<std::string> required_extensions(const plugin_utils::WristPoseSource::Requirements& wrist, bool status)
{
    std::vector<std::string> out = core::DeviceIOSession::get_required_extensions(wrist.trackers);
    const auto add = [&out](const auto& more)
    {
        for (const auto& extension : more)
            if (std::find(out.begin(), out.end(), extension) == out.end())
                out.emplace_back(extension);
    };
    add(plugin_utils::HandInjector::get_required_extensions());
    add(wrist.extensions);
    add(std::vector<std::string>{ XR_NVX1_DEVICE_INTERFACE_BASE_EXTENSION_NAME });
    if (status)
        add(plugin_utils::PluginDeviceStatusPublisher::get_required_extensions());
    return out;
}

bool same_pose(const XrPosef& a, const XrPosef& b)
{
    return a.position.x == b.position.x && a.position.y == b.position.y && a.position.z == b.position.z &&
           a.orientation.x == b.orientation.x && a.orientation.y == b.orientation.y &&
           a.orientation.z == b.orientation.z && a.orientation.w == b.orientation.w;
}

//! Another producer holding the hand makes HandInjector's xrCreatePushDeviceNV fail with XR_ERROR_RUNTIME_FAILURE
//! (see remote_device_bridge). Any other error is the session's.
bool slot_refused(const std::system_error& e)
{
    return std::strcmp(e.code().category().name(), "XrResult") == 0 && e.code().value() == XR_ERROR_RUNTIME_FAILURE &&
           std::string_view(e.what()).starts_with("xrCreatePushDeviceNV(");
}

XrPosef to_xr(const JointPose& joint)
{
    return XrPosef{ { joint.orientation_xyzw[0], joint.orientation_xyzw[1], joint.orientation_xyzw[2],
                      joint.orientation_xyzw[3] },
                    { joint.position[0], joint.position[1], joint.position[2] } };
}

std::array<float, kFkAngleCount> to_fk_angles(const Angles& angles)
{
    std::array<float, kFkAngleCount> out{};
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<float>(angles[i]);
    return out;
}

} // namespace

plugin_utils::WristSourceConfig wrist_config_from_environment()
{
    plugin_utils::WristSourceConfig config;
    config.mode = plugin_utils::wrist_source_mode_from_env("KAVANA_WRIST_SOURCE", plugin_utils::WristSourceMode::Auto);
    config.left_aim_to_wrist = plugin_utils::pose_from_env("KAVANA_AIM_TO_WRIST_LEFT", kIdentity);
    config.right_aim_to_wrist = plugin_utils::pose_from_env("KAVANA_AIM_TO_WRIST_RIGHT", kIdentity);
    return config;
}

OpenXrOutput::OpenXrOutput(const OpenXrOutputConfig& config, KavanaPlugin& plugin) : plugin_(plugin)
{
    auto requirements = plugin_utils::WristPoseSource::collect_requirements(config.wrist.mode);
    session_ = std::make_shared<core::OpenXRSession>(
        "KavanaPlugin", required_extensions(requirements, !config.plugin_root_id.empty()));
    const auto handles = session_->get_handles();
    deviceio_ = core::DeviceIOSession::run(requirements.trackers, handles);
    time_converter_.emplace(handles);
    wrists_ = std::make_unique<plugin_utils::WristPoseSource>(
        config.wrist, handles, deviceio_.get(), std::move(requirements.controller_tracker));
    if (!config.plugin_root_id.empty())
        status_ = std::make_unique<plugin_utils::PluginDeviceStatusPublisher>(handles, config.plugin_root_id);
    for (std::size_t i = 0; i < sides_.size(); ++i)
        sides_[i].hand = plugin_.hand(i);
    logger()->info("OpenXR session up: wrist source {}", plugin_utils::to_string(config.wrist.mode));
}

OpenXrOutput::~OpenXrOutput()
{
    // Injectors first: each tells the runtime its hand is inactive before the session goes.
    for (auto& side : sides_)
        side.injector.reset();
}

void OpenXrOutput::update(std::int64_t now_ns)
{
    deviceio_->update(); // WristPoseSource reads the controllers through this session, on this thread.
    const XrTime time = time_converter_->convert_monotonic_ns_to_xrtime(now_ns);
    for (std::size_t i = 0; i < sides_.size(); ++i)
        if (sides_[i].hand)
            push(i, sides_[i], now_ns, time);
}

void OpenXrOutput::push(std::size_t index, Side& side, std::int64_t now_ns, XrTime time)
{
    const Hand::Latest latest = side.hand->latest();
    const HandHold hold = decide_hold(now_ns, latest.angles_ns, side.hand->hold_start_ns());
    if (hold != side.hold)
        logger()->info("{} hand: {} -> {}", kSideNames[index], hand_hold_name(side.hold), hand_hold_name(hold));
    side.hold = hold;

    if (hold == HandHold::Released)
    {
        side.injector.reset(); // readers see isActive = false
        side.slot_retry_ns.reset();
        side.wrist_tracked = false;
        return;
    }
    if (!side.injector)
    {
        if (side.slot_retry_ns && now_ns < *side.slot_retry_ns)
            return;
        const auto handles = session_->get_handles();
        try
        {
            side.injector = std::make_unique<plugin_utils::HandInjector>(
                handles.instance, handles.session, index == 0 ? XR_HAND_LEFT_EXT : XR_HAND_RIGHT_EXT, handles.space);
        }
        catch (const std::system_error& e)
        {
            if (!slot_refused(e))
                throw;
            // Only this hand waits; the other one goes on.
            if (!side.slot_retry_ns)
                logger()->warn("{} hand: OpenXR refused it ({}); another producer may hold it. Retrying every {} s",
                               kSideNames[index], e.what(), kSlotRetryNs / 1'000'000'000);
            side.slot_retry_ns = now_ns + kSlotRetryNs;
            side.wrist_tracked = false;
            return;
        }
        if (side.slot_retry_ns)
            logger()->info("{} hand: OpenXR accepted it", kSideNames[index]);
        side.slot_retry_ns.reset();
    }

    const plugin_utils::WristSample wrist = wrists_->query(index == 0, time);
    const bool wrist_changed = wrist.valid && !same_pose(wrist.pose, side.wrist_pose);
    if (wrist.valid)
        side.wrist_pose = wrist.pose;

    // FK only when the model gave new angles (every hop), shown with a new wrist pose; the first shape does not wait.
    if (latest.angles && latest.angles_ns != side.fk_angles_ns)
    {
        if (!side.shape_waiting_ns)
            side.shape_waiting_ns = now_ns;
        if (!side.fk_angles_ns || !wrist.valid || shape_due(now_ns, *side.shape_waiting_ns, wrist_changed))
        {
            side.joints = forward_kinematics(side.hand->geometry(), to_fk_angles(*latest.angles), side.hand->is_left());
            side.fk_angles_ns = latest.angles_ns;
            side.shape_waiting_ns.reset();
        }
    }

    side.wrist_tracked = wrist.valid && wrist.tracked;
    if (side.wrist_valid != wrist.valid)
        logger()->info("{} hand: wrist pose {}", kSideNames[index],
                       wrist.valid ? "from the headset" : "none yet: the hand stays at the space origin");
    side.wrist_valid = wrist.valid;
    const bool shape = hold == HandHold::Live || hold == HandHold::HoldLast;
    std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> joints{};
    for (std::size_t j = 0; j < joints.size(); ++j)
    {
        const JointPose& local = side.joints[j];
        joints[j].radius = local.radius;
        joints[j].pose = kIdentity;
        if (!shape || !local.valid)
            continue; // no valid bits: the hand is present with nothing to show
        // Without a wrist pose the hand stays at the space origin, valid but not tracked.
        joints[j].pose = wrist.valid ? oxr_utils::multiply_poses(wrist.pose, to_xr(local)) : to_xr(local);
        joints[j].locationFlags = kValidFlags | (hold == HandHold::Live && side.wrist_tracked ? kTrackedFlags : 0);
    }
    side.injector->push(joints.data(), time);
}

plugin_utils::PluginDeviceStatusEntry OpenXrOutput::status_of(std::size_t index, const Side& side) const
{
    using namespace core;
    const std::string path = std::string("/hand/") + kSideNames[index];
    if (!side.hand)
        return { path, PluginDeviceState_DISABLED, PluginDeviceReason_DISABLED_BY_CONFIGURATION,
                 std::string("no band set (KAVANA_BAND_") + (index == 0 ? "LEFT" : "RIGHT") + ")" };
    const Band& band = side.hand->band();
    const std::string state = band.state();
    const bool seen = band.counters().opens.load() > 0;
    if (state.starts_with("licence refused"))
        return { path, seen ? PluginDeviceState_DEGRADED : PluginDeviceState_UNKNOWN, PluginDeviceReason_DEVICE_ERROR,
                 "band: " + state };
    if (state != "streaming")
        return { path, seen ? PluginDeviceState_DISCONNECTED : PluginDeviceState_UNKNOWN,
                 PluginDeviceReason_NO_HARDWARE_SIGNAL, "band: " + state };
    if (side.slot_retry_ns)
        return { path, PluginDeviceState_DEGRADED, PluginDeviceReason_DEVICE_ERROR,
                 "OpenXR refused the hand: another producer may hold it" };
    switch (side.hold)
    {
    case HandHold::Live:
        if (side.wrist_tracked)
            return { path, PluginDeviceState_CONNECTED, PluginDeviceReason_NONE, {} };
        return { path, PluginDeviceState_DEGRADED, PluginDeviceReason_NO_CURRENT_DATA,
                 "no tracked wrist pose from the headset" };
    case HandHold::HoldLast:
        return { path, PluginDeviceState_DEGRADED, PluginDeviceReason_NO_CURRENT_DATA,
                 "no new EMG: holding the last hand shape" };
    case HandHold::Invalid:
        return { path, PluginDeviceState_DEGRADED, PluginDeviceReason_NO_CURRENT_DATA,
                 side.fk_angles_ns ? "no new EMG for over a second" : "collecting the first EMG window" };
    case HandHold::Released:
        break;
    }
    return { path, PluginDeviceState_DEGRADED, PluginDeviceReason_NO_CURRENT_DATA, "no hand angles yet" };
}

void OpenXrOutput::publish_status(std::int64_t now_ns)
{
    if (!status_)
        return;
    std::vector<plugin_utils::PluginDeviceStatusEntry> entries;
    for (std::size_t i = 0; i < sides_.size(); ++i)
        entries.push_back(status_of(i, sides_[i]));
    status_->publish_if_changed(entries, now_ns);
}

} // namespace kavana
} // namespace plugins
