// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/transport.hpp>

#include <memory>
#include <string>
#include <vector>

// Per-track device NV12 processing. Returned pixels own their allocation and may
// outlive this processor; source leases remain held until all GPU reads finish.
class GpuProcessor
{
public:
    explicit GpuProcessor(std::vector<std::string> steps);
    ~GpuProcessor();
    isaaccapture::media_transport::DecodedFrame process(const isaaccapture::media_transport::DecodedFrame& frame);

private:
    struct State;
    std::vector<std::string> steps;
    std::unique_ptr<State> state;
};
