// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device.hpp"

#include <log_bridge/logger.hpp>

#include <span>
#include <stdexcept>

namespace plugins::camera_orbbec_ego
{
bool AppliedControls::Control::is_mode() const
{
    return id == OB_PROP_COLOR_AUTO_EXPOSURE_BOOL || id == OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL;
}

void AppliedControls::Control::write(const ob::Device& device, std::int32_t value) const
{
    if (is_mode())
        device.setBoolProperty(id, value != 0);
    else
        device.setIntProperty(id, value);
    const auto actual = is_mode() ? device.getBoolProperty(id) : device.getIntProperty(id);
    if (actual != value)
        throw std::runtime_error(std::string(name) + " read back " + std::to_string(actual) + ", expected " +
                                 std::to_string(value));
}

AppliedControls::AppliedControls(const ob::Device& device, const Settings& settings) : m_device(device)
{
    const auto remember = [&](OBPropertyID id, const char* name, std::optional<std::int32_t> requested)
    {
        if (!m_device.isPropertySupported(id, OB_PERMISSION_READ_WRITE))
            throw std::runtime_error(std::string("EGO requires read and write access to ") + name);
        auto& control = m_controls.emplace_back(id, name, requested, 0);
        control.original = control.is_mode() ? m_device.getBoolProperty(id) : m_device.getIntProperty(id);
        return control.original;
    };

    // Enabling auto on a manual camera can change values that the user did not set.
    if (settings.auto_exposure)
    {
        const auto automatic = remember(OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, "auto_exposure", settings.auto_exposure);
        const bool to_auto = !automatic && *settings.auto_exposure;
        if (settings.exposure || to_auto)
            remember(OB_PROP_COLOR_EXPOSURE_INT, "exposure", settings.exposure);
        if (settings.gain || to_auto)
            remember(OB_PROP_COLOR_GAIN_INT, "gain", settings.gain);
    }
    if (settings.auto_white_balance)
    {
        const auto automatic =
            remember(OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, "auto_white_balance", settings.auto_white_balance);
        if (settings.white_balance || (!automatic && *settings.auto_white_balance))
            remember(OB_PROP_COLOR_WHITE_BALANCE_INT, "white_balance", settings.white_balance);
    }
    if (settings.brightness)
        remember(OB_PROP_COLOR_BRIGHTNESS_INT, "brightness", settings.brightness);
    if (settings.contrast)
        remember(OB_PROP_COLOR_CONTRAST_INT, "contrast", settings.contrast);
    if (settings.saturation)
        remember(OB_PROP_COLOR_SATURATION_INT, "saturation", settings.saturation);
    if (settings.sharpness)
        remember(OB_PROP_COLOR_SHARPNESS_INT, "sharpness", settings.sharpness);
    if (settings.power_frequency)
        remember(OB_PROP_COLOR_POWER_LINE_FREQUENCY_INT, "power_frequency", settings.power_frequency);
}

void AppliedControls::apply(const ob::Pipeline& video)
{
    if (m_controls.empty())
        return;
    // EGO can reset image controls while the video profile is starting.
    if (!video.waitForFrameset(5000))
        throw std::runtime_error("No EGO video frame before applying colour controls");

    // The SDK reports ranges for the active video profile.
    for (const auto& control : m_controls)
    {
        if (!control.requested || control.is_mode())
            continue;
        const auto range = m_device.getIntPropertyRange(control.id);
        const std::int64_t span = static_cast<std::int64_t>(range.max) - range.min;
        if (span < 0 || (span > 0 && range.step > span))
            throw std::runtime_error(std::string("Invalid EGO control range for ") + control.name);
        const std::int64_t value = *control.requested;
        if (value < range.min || value > range.max || (range.step > 0 && (value - range.min) % range.step != 0))
            throw std::invalid_argument(std::string(control.name) + "=" + std::to_string(value) + " requires range [" +
                                        std::to_string(range.min) + ", " + std::to_string(range.max) + "] step " +
                                        std::to_string(range.step));
    }
    while (m_attempted < m_controls.size())
    {
        // A failed SDK write can already have changed the value and, for automatic
        // modes, the manual values saved immediately after it.
        const auto& control = m_controls[m_attempted++];
        while (m_attempted < m_controls.size() && !m_controls[m_attempted].requested)
            ++m_attempted;
        control.write(m_device, *control.requested);
    }
}

AppliedControls::~AppliedControls() noexcept
{
    // Restore manual mode before its values and automatic mode only after them.
    for (bool enable_auto : { false, true })
    {
        for (const auto& control : std::span(m_controls).first(m_attempted))
        {
            if ((control.is_mode() && control.original != 0) != enable_auto)
                continue;
            try
            {
                control.write(m_device, control.original);
            }
            catch (const std::exception& error)
            {
                isaaccapture::Logger::get("isaaccapture.camera.OrbbecEgo")
                    ->warn("Could not restore EGO {}: {}", control.name, error.what());
            }
        }
    }
}
} // namespace plugins::camera_orbbec_ego
