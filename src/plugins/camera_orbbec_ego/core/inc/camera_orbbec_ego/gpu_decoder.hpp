// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/types.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace plugins::camera_orbbec_ego::detail
{
// Each eye owns its decoder on the thread that creates, uses and destroys it.
class GpuDecoder
{
public:
    explicit GpuDecoder(const core::camera::StreamDescription& stream);
    ~GpuDecoder();

    // True when the NV12 slot is ready for readers. False leaves it for the SDK path.
    bool decode(std::span<const std::uint8_t> jpeg, core::camera::CudaAddress destination);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
} // namespace plugins::camera_orbbec_ego::detail
