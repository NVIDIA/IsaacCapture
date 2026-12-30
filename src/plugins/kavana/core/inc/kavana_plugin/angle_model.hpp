// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sidecar.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace plugins
{
namespace kavana
{

//! Preprocessed EMG [8 × window] (channel-major) → 20 joint angles in degrees, angle_names() order.
//! An instance serves one thread at a time.
class AngleModel
{
public:
    virtual ~AngleModel() = default;
    virtual void infer(std::span<const float> x, std::array<float, kAngleCount>& out) = 0;
    //! For the log: "toy (built in)", or the trained model's label.
    virtual std::string description() const = 0;
};

//! splitmix64 (Steele, Lea and Flood 2014): a fixed sequence on every build, unlike the std:: distributions.
class SplitMix64
{
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed)
    {
    }
    std::uint64_t next();
    //! Uniform in [-1, 1), from the top 53 bits of next().
    double next_signed_unit();

private:
    std::uint64_t state_;
};

//! The built-in model: the RMS of each normalised channel over the window, one linear layer (fixed pseudo-random
//! weights of a few degrees per unit RMS, bias = the middle of each joint's limits), clipped to the limits. A hand
//! that moves a little when the wearer tenses the arm; it does not track fingers.
class ToyModel final : public AngleModel
{
public:
    static constexpr std::uint64_t kSeed = 0x6B6176616E612D31; // "kavana-1"
    static constexpr double kGainDegPerRms = 2.0;

    explicit ToyModel(const Sidecar& sidecar);
    void infer(std::span<const float> x, std::array<float, kAngleCount>& out) override;
    std::string description() const override;

    double weight(std::size_t angle, std::size_t channel) const
    {
        return weights_[angle][channel];
    }

private:
    std::size_t window_;
    std::array<std::array<double, kModelChannels>, kAngleCount> weights_{};
    std::array<double, kAngleCount> lo_{};
    std::array<double, kAngleCount> hi_{};
};

//! A trained model on ONNX Runtime (CPU): input `sidecar.onnx_input` [1, 8, window], output `sidecar.onnx_output`
//! [1, 20]. Throws std::runtime_error when the file does not load or its tensors differ.
std::unique_ptr<AngleModel> make_onnx_model(const std::string& onnx_path, const Sidecar& sidecar, int threads);

} // namespace kavana
} // namespace plugins
