// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/angle_model.hpp"

#include <algorithm>
#include <cstdint>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <vector>

namespace plugins
{
namespace kavana
{
namespace
{

// One environment per process, created on first use; sessions hold it, so it lives until exit.
Ort::Env& ort_env()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "kavana");
    return env;
}

std::string shape_text(const std::vector<std::int64_t>& shape)
{
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i)
        out += (i ? ", " : "") + std::to_string(shape[i]);
    return out + "]";
}

class OnnxModel final : public AngleModel
{
public:
    OnnxModel(const std::string& path, const Sidecar& sidecar, int threads)
        : input_name_(sidecar.onnx_input),
          output_name_(sidecar.onnx_output),
          description_(sidecar.label),
          input_(kModelChannels * static_cast<std::size_t>(sidecar.window))
    {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(std::max(threads, 1));
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // Inference runs once per hop; spinning workers would burn a core between runs.
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        session_ = Ort::Session(ort_env(), path.c_str(), options);

        const std::vector<std::int64_t> in = tensor_shape(true, input_name_);
        const std::vector<std::int64_t> out = tensor_shape(false, output_name_);
        const auto fits = [](std::int64_t dim, std::int64_t want) { return dim < 0 || dim == want; };
        if (in.size() != 3 || !fits(in[0], 1) || !fits(in[1], kModelChannels) || !fits(in[2], sidecar.window))
            throw std::runtime_error("input '" + input_name_ + "' has shape " + shape_text(in) +
                                     ", the sidecar needs [1, 8, " + std::to_string(sidecar.window) + "]");
        if (out.empty() || !fits(out.back(), kAngleCount))
            throw std::runtime_error("output '" + output_name_ + "' has shape " + shape_text(out) + ", expected [1, 20]");

        const std::int64_t shape[3] = { 1, static_cast<std::int64_t>(kModelChannels), sidecar.window };
        const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        input_tensor_ = Ort::Value::CreateTensor<float>(memory, input_.data(), input_.size(), shape, 3);
    }

    void infer(std::span<const float> x, std::array<float, kAngleCount>& out) override
    {
        if (x.size() != input_.size())
            throw std::invalid_argument("onnx model: the input takes 8 × window floats");
        std::copy(x.begin(), x.end(), input_.begin());
        const char* in_name = input_name_.c_str();
        const char* out_name = output_name_.c_str();
        std::vector<Ort::Value> result =
            session_.Run(Ort::RunOptions{ nullptr }, &in_name, &input_tensor_, 1, &out_name, 1);
        const Ort::TensorTypeAndShapeInfo info = result.at(0).GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || info.GetElementCount() != kAngleCount)
            throw std::runtime_error("onnx model: output '" + output_name_ + "' is not 20 floats");
        const float* values = result[0].GetTensorData<float>();
        std::copy(values, values + kAngleCount, out.begin());
    }

    std::string description() const override
    {
        return description_;
    }

private:
    std::vector<std::int64_t> tensor_shape(bool input, const std::string& name)
    {
        Ort::AllocatorWithDefaultOptions allocator;
        const std::size_t count = input ? session_.GetInputCount() : session_.GetOutputCount();
        std::string names;
        for (std::size_t i = 0; i < count; ++i)
        {
            const Ort::AllocatedStringPtr found =
                input ? session_.GetInputNameAllocated(i, allocator) : session_.GetOutputNameAllocated(i, allocator);
            if (name == found.get())
            {
                const Ort::TypeInfo type = input ? session_.GetInputTypeInfo(i) : session_.GetOutputTypeInfo(i);
                const auto tensor = type.GetTensorTypeAndShapeInfo();
                if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("tensor '" + name + "' is not float32");
                return tensor.GetShape();
            }
            names += (names.empty() ? "" : ", ") + std::string(found.get());
        }
        throw std::runtime_error(std::string(input ? "the model's inputs are " : "the model's outputs are ") + names +
                                 ", not '" + name + "'");
    }

    std::string input_name_;
    std::string output_name_;
    std::string description_;
    std::vector<float> input_;
    Ort::Session session_{ nullptr };
    Ort::Value input_tensor_{ nullptr };
};

} // namespace

std::unique_ptr<AngleModel> make_onnx_model(const std::string& onnx_path, const Sidecar& sidecar, int threads)
{
    try
    {
        return std::make_unique<OnnxModel>(onnx_path, sidecar, threads);
    }
    catch (const std::exception& e)
    {
        throw std::runtime_error(onnx_path + ": " + e.what());
    }
}

} // namespace kavana
} // namespace plugins
