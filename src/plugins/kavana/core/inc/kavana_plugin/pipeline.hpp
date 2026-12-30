// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "angle_model.hpp"
#include "emg_ring.hpp"
#include "preprocess.hpp"
#include "sidecar.hpp"
#include "smoothing.hpp"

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

struct LoadedModel
{
    Sidecar sidecar;
    std::unique_ptr<AngleModel> model;
};

//! The sidecar of a trained model: its path with the extension replaced by ".json".
std::string sidecar_path_for(const std::string& onnx_path);

//! `onnx_path` empty: the built-in toy. Otherwise the trained model and the sidecar next to it. Throws on any
//! problem with either file.
LoadedModel load_model(const std::string& onnx_path, int threads);

//! One hand's angles from its band's EMG: preprocess → model → pose limits → One Euro. One thread at a time.
class AnglePipeline
{
public:
    explicit AnglePipeline(LoadedModel loaded);

    const Sidecar& sidecar() const
    {
        return loaded_.sidecar;
    }
    const AngleModel& model() const
    {
        return *loaded_.model;
    }

    struct Result
    {
        Angles angles{}; //!< limited and smoothed, degrees
        std::array<float, kAngleCount> raw{}; //!< the model's own output
        double preprocess_ms = 0;
        double model_ms = 0;
    };

    //! Runs on a snapshot of sidecar().samples_needed() samples. A snapshot from another stream than the last call's
    //! restarts the smoother.
    void run(const EmgRing::Snapshot& snapshot, Result& out);

private:
    LoadedModel loaded_;
    Preprocessor preprocess_;
    OneEuro smoother_;
    std::vector<float> x_;
    std::optional<std::uint64_t> stream_;
};

} // namespace kavana
} // namespace plugins
