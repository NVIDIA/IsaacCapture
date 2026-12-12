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
    /// Validate ordered step names; dimension-dependent preparation occurs on the first frame.
    explicit GpuProcessor(std::vector<std::string> steps);
    ~GpuProcessor();
    /// Synchronous, single-threaded NV12 processing; retains source pixels until GPU reads finish.
    /// Throws invalid_argument for invalid input and runtime_error if all eight output leases are held.
    /// Returned pixels own a pool lease and may outlive this processor.
    isaaccapture::media_transport::DecodedFrame process(const isaaccapture::media_transport::DecodedFrame& frame);

private:
    struct State;
    std::vector<std::string> steps;
    std::unique_ptr<State> state;
};
