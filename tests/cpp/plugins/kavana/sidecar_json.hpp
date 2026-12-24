// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <kavana_plugin/sidecar.hpp>

#include <iomanip>
#include <sstream>
#include <string>

namespace kavana_test
{

//! A `kavana-kinematics/1` sidecar as JSON text: the toy's filters, limits and smoother, with a short window
//! (200 + 50) and the channel order, mean and std below. `extra` is spliced into the top-level object.
inline std::string synthetic_sidecar_json(const std::string& extra = {})
{
    const plugins::kavana::Sidecar toy = plugins::kavana::toy_sidecar();
    std::ostringstream o;
    o << std::setprecision(17);
    const auto list = [&o](const auto& values)
    {
        o << '[';
        bool first = true;
        for (const auto v : values)
        {
            o << (first ? "" : ", ") << v;
            first = false;
        }
        o << ']';
    };
    const auto filter = [&](const plugins::kavana::FilterSpec& f)
    {
        o << "{\"b\": ";
        list(f.b);
        o << ", \"a\": ";
        list(f.a);
        o << ", \"zi\": ";
        list(f.zi);
        o << ", \"padlen\": " << f.padlen << ", \"padtype\": \"odd\"}";
    };
    o << "{\"format\": \"kavana-kinematics/1\", \"label\": \"synthetic\", \"hand\": \"right\", "
      << "\"fs_hz\": 2000, \"window\": 200, \"pad\": 50, \"hop_s\": 0.1, "
      << "\"channel_order\": [2, 0, 3, 1, 7, 5, 4, 6], \"classes\": [";
    for (std::size_t i = 0; i < plugins::kavana::kAngleCount; ++i)
        o << (i ? ", " : "") << '"' << plugins::kavana::angle_names()[i] << '"';
    o << "], \"norm_mean\": [0.0, 1e-4, -2e-4, 3e-4, 0.0, -1e-4, 2e-4, 0.0], "
      << "\"norm_std\": [0.01, 0.02, 0.015, 0.01, 0.03, 0.012, 0.02, 0.025], \"filters\": {\"highpass\": ";
    filter(toy.highpass);
    o << ", \"notch\": ";
    filter(toy.notch);
    o << "}, \"pose_prior\": {\"enabled\": true, \"k\": null, \"limits\": true, \"lo\": ";
    list(toy.pose_prior.lo);
    o << ", \"hi\": ";
    list(toy.pose_prior.hi);
    o << "}, \"smoother\": {\"kind\": \"one_euro\", \"min_cutoff\": 1.0, \"beta\": 0.01, \"d_cutoff\": 1.0, "
      << "\"max_gap_s\": 0.5}, \"onnx\": {\"input\": \"emg\", \"output\": \"angles_deg\"}" << extra << '}';
    return o.str();
}

} // namespace kavana_test
