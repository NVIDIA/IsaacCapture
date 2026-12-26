// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Hand tracking data injection via push devices

#include "inc/oxr/hand_injector.hpp"

#include <oxr_utils/oxr_funcs.hpp>
#include <oxr_utils/pose_conversions.hpp>
#include <schema/hand_generated.h>

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>

namespace core
{

namespace
{
//! The remote bridge recognizes this category by name and reads code().value().
class XrResultCategory final : public std::error_category
{
public:
    const char* name() const noexcept override
    {
        return "XrResult";
    }
    std::string message(int value) const override
    {
        return std::to_string(value);
    }
};

void CheckXrResult(XrResult result, const char* message)
{
    static const XrResultCategory category;
    if (XR_FAILED(result))
    {
        // what() reads "<message> failed with XrResult: <code>".
        throw std::system_error(result, category, std::string(message) + " failed with XrResult");
    }
}
} // namespace

std::vector<std::string> HandInjector::get_required_extensions()
{
    std::vector<std::string> extensions = { XR_NVX1_DEVICE_INTERFACE_BASE_EXTENSION_NAME };
    for (const auto& ext : core::XrTimeConverter::get_required_extensions())
    {
        extensions.push_back(ext);
    }
    return extensions;
}

HandInjector::HandInjector(XrInstance instance, XrSession session, XrHandEXT hand, XrSpace base_space)
    : time_converter_(core::OpenXRSessionHandles{ instance, session, base_space, ::xrGetInstanceProcAddr })
{
    try
    {
        load_functions(instance);
        create_device(session, hand, base_space);
    }
    catch (...)
    {
        cleanup();
        throw;
    }
}

HandInjector::~HandInjector()
{
    cleanup();
}

void HandInjector::load_functions(XrInstance instance)
{
    core::loadExtensionFunction(
        instance, xrGetInstanceProcAddr, "xrCreatePushDeviceNV", reinterpret_cast<PFN_xrVoidFunction*>(&pfn_create_));
    core::loadExtensionFunction(
        instance, xrGetInstanceProcAddr, "xrDestroyPushDeviceNV", reinterpret_cast<PFN_xrVoidFunction*>(&pfn_destroy_));
    core::loadExtensionFunction(instance, xrGetInstanceProcAddr, "xrPushDevicePushHandTrackingNV",
                                reinterpret_cast<PFN_xrVoidFunction*>(&pfn_push_));
}

void HandInjector::create_device(XrSession session, XrHandEXT hand, XrSpace base_space)
{
    XrPushDeviceHandTrackingInfoNV hand_info{ XR_TYPE_PUSH_DEVICE_HAND_TRACKING_INFO_NV };
    hand_info.hand = hand;
    hand_info.jointSet = XR_HAND_JOINT_SET_DEFAULT_EXT;

    XrPushDeviceCreateInfoNV create_info{ XR_TYPE_PUSH_DEVICE_CREATE_INFO_NV };
    create_info.next = &hand_info;
    create_info.baseSpace = base_space;
    create_info.deviceTypeUuidValid = XR_FALSE;
    create_info.deviceUuidValid = XR_FALSE;
    strncpy(create_info.localizedName, hand == XR_HAND_LEFT_EXT ? "Left Hand" : "Right Hand",
            sizeof(create_info.localizedName) - 1);
    create_info.localizedName[sizeof(create_info.localizedName) - 1] = '\0';
    strncpy(create_info.serial, hand == XR_HAND_LEFT_EXT ? "LEFT" : "RIGHT", sizeof(create_info.serial) - 1);
    create_info.serial[sizeof(create_info.serial) - 1] = '\0';

    // remote_device_bridge recognizes a hand owned by another process by this "xrCreatePushDeviceNV(" prefix.
    CheckXrResult(pfn_create_(session, &create_info, nullptr, &device_),
                  (std::string("xrCreatePushDeviceNV(") + (hand == XR_HAND_LEFT_EXT ? "left" : "right") + ")").c_str());
}

void HandInjector::push(const XrHandJointLocationEXT* joints, XrTime timestamp)
{
    if (device_ == XR_NULL_HANDLE)
    {
        throw std::runtime_error("HandInjector: push device not initialized");
    }

    XrPushDeviceHandTrackingDataNV data{ XR_TYPE_PUSH_DEVICE_HAND_TRACKING_DATA_NV };
    data.timestamp = timestamp;
    data.jointCount = XR_HAND_JOINT_COUNT_EXT;
    data.jointLocations = joints;

    CheckXrResult(pfn_push_(device_, &data), "xrPushDevicePushHandTrackingNV");
}

void HandInjector::push(const HandJoints& joints)
{
    static_assert(HandJoint_NUM_JOINTS == XR_HAND_JOINT_COUNT_EXT);
    std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> locations{};
    for (size_t i = 0; i < locations.size(); ++i)
    {
        const auto& joint = *joints.poses()->Get(i);
        if (!joint.is_valid())
        {
            continue;
        }
        auto& location = locations[i];
        location.pose = oxr_utils::to_xr_posef(joint.pose());
        location.radius = joint.radius();
        const auto& [x, y, z] = location.pose.position;
        const auto& q = location.pose.orientation;
        const float norm_squared = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(norm_squared) ||
            std::abs(norm_squared - 1.0f) > 1e-4f || !std::isfinite(location.radius) || location.radius < 0)
        {
            throw std::invalid_argument("Invalid pose or radius for hand joint " + std::to_string(i));
        }
        location.locationFlags = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT |
                                 XR_SPACE_LOCATION_POSITION_TRACKED_BIT | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;
    }
    push(locations.data(), time_converter_.os_monotonic_now());
}

void HandInjector::cleanup()
{
    if (pfn_destroy_ && device_ != XR_NULL_HANDLE)
    {
        // Best-effort: signal inactive before destroying so readers see is_active=false.
        // If the clock fails we skip the push rather than sending a bogus timestamp;
        // the subsequent device destruction still tears down the push device cleanly.
        if (pfn_push_)
        {
            try
            {
                XrTime time = time_converter_.os_monotonic_now();
                XrHandJointLocationEXT dummy{};
                XrPushDeviceHandTrackingDataNV data{ XR_TYPE_PUSH_DEVICE_HAND_TRACKING_DATA_NV };
                data.timestamp = time;
                data.jointCount = 0;
                data.jointLocations = &dummy;
                pfn_push_(device_, &data);
            }
            catch (const std::exception& e)
            {
                logger_->warn("cleanup: skipping inactive push, clock failed: {}", e.what());
            }
        }
        pfn_destroy_(device_);
        device_ = XR_NULL_HANDLE;
    }
}

} // namespace core
