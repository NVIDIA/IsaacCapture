// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace plugins
{
namespace kavana
{

//! EMG channels a model reads (the band's 8).
constexpr std::size_t kModelChannels = 8;
//! Joint angles a model gives, in degrees, in the order of angle_names().
constexpr std::size_t kAngleCount = 20;

//! "thumb.cmc_flex", "thumb.cmc_abd", ... "pinky.dip_flex": the names a sidecar's `classes` must list, in this order.
const std::array<std::string_view, kAngleCount>& angle_names();

//! One IIR stage of the preprocessing, as scipy designed it: `a[0] == 1`, `zi = lfilter_zi(b, a)`.
struct FilterSpec
{
    std::vector<double> b;
    std::vector<double> a;
    std::vector<double> zi;
    int padlen = 0; //!< filtfilt's odd extension on each side
};

//! Per-angle clip limits (`pose_prior`); applied only when both `enabled` and `limits` are set.
struct PosePrior
{
    bool enabled = false;
    bool limits = false;
    std::array<double, kAngleCount> lo{};
    std::array<double, kAngleCount> hi{};
};

//! One Euro filter settings (`smoother`); kind "off" passes the angles through.
struct SmootherSpec
{
    std::string kind = "one_euro";
    double min_cutoff = 0;
    double beta = 0;
    double d_cutoff = 0;
    double max_gap_s = 0; //!< a longer gap between two windows restarts the filter
};

//! A model's settings: the `kavana-kinematics/1` sidecar next to a trained `.onnx`, or the built-in toy's.
struct Sidecar
{
    std::string label;
    std::string hand; //!< "left" or "right"
    int fs_hz = 0;
    int window = 0; //!< model input length, samples
    int pad = 0; //!< samples filtered on the left of the window and then dropped
    double hop_s = 0;
    std::array<int, kModelChannels> channel_order{}; //!< model channel i reads band channel channel_order[i]
    std::array<double, kModelChannels> norm_mean{}; //!< per model channel, model units
    std::array<double, kModelChannels> norm_std{};
    FilterSpec highpass;
    FilterSpec notch;
    PosePrior pose_prior;
    SmootherSpec smoother;
    std::string onnx_input = "emg";
    std::string onnx_output = "angles_deg";
    //! The sidecar's `hand_geometry` object as JSON text; empty when it has none.
    std::string hand_geometry_json;
    bool builtin = false; //!< true for toy_sidecar()

    std::size_t samples_needed() const
    {
        return static_cast<std::size_t>(window) + static_cast<std::size_t>(pad);
    }
};

//! Parses and checks a sidecar; throws std::invalid_argument naming the field at fault.
Sidecar parse_sidecar(std::string_view json);

//! Reads and parses the sidecar file at `path`; errors name the file.
Sidecar load_sidecar(const std::string& path);

//! The built-in toy model's settings: label "toy", 2 kHz, 1 s window, 0.25 s pad, 0.1 s hop, a 20 Hz order-4
//! Butterworth high-pass and a 50 Hz Q 30 notch, mean 0 and one generic standard deviation, nominal joint ranges.
Sidecar toy_sidecar();

} // namespace kavana
} // namespace plugins
