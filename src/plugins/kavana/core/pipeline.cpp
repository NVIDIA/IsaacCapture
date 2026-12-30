// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/pipeline.hpp"

#include <chrono>
#include <filesystem>
#include <stdexcept>

namespace plugins
{
namespace kavana
{
namespace
{

double ms_since(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

std::string sidecar_path_for(const std::string& onnx_path)
{
    return std::filesystem::path(onnx_path).replace_extension(".json").string();
}

LoadedModel load_model(const std::string& onnx_path, int threads)
{
    if (onnx_path.empty())
    {
        Sidecar sidecar = toy_sidecar();
        auto model = std::make_unique<ToyModel>(sidecar);
        return { std::move(sidecar), std::move(model) };
    }
    Sidecar sidecar = load_sidecar(sidecar_path_for(onnx_path));
    auto model = make_onnx_model(onnx_path, sidecar, threads);
    return { std::move(sidecar), std::move(model) };
}

AnglePipeline::AnglePipeline(LoadedModel loaded)
    : loaded_(std::move(loaded)),
      preprocess_(loaded_.sidecar),
      smoother_(loaded_.sidecar.smoother),
      x_(preprocess_.output_size())
{
    if (!loaded_.model)
        throw std::invalid_argument("AnglePipeline: no model");
}

void AnglePipeline::run(const EmgRing::Snapshot& snapshot, Result& out)
{
    if (stream_ != snapshot.stream)
    {
        smoother_.reset();
        stream_ = snapshot.stream;
    }
    auto start = std::chrono::steady_clock::now();
    preprocess_.process(snapshot.samples, snapshot.scale, snapshot.bits, x_);
    out.preprocess_ms = ms_since(start);

    start = std::chrono::steady_clock::now();
    loaded_.model->infer(x_, out.raw);
    out.model_ms = ms_since(start);

    for (std::size_t i = 0; i < kAngleCount; ++i)
        out.angles[i] = out.raw[i];
    apply_pose_limits(loaded_.sidecar.pose_prior, out.angles);
    smoother_.apply(out.angles, static_cast<double>(snapshot.newest_ns - snapshot.first_ns) * 1e-9);
}

} // namespace kavana
} // namespace plugins
