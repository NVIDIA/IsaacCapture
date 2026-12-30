// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "gpu_step.hpp"

namespace camera_bridge
{

/// Parameters of the example warp. The defaults are a visible but modest ripple.
struct SineWarpParams
{
    /// Peak horizontal displacement in luma pixels. Zero makes the operation an identity.
    float amplitude_px = 8.0F;
    /// Rows per full sine period.
    float wavelength_px = 128.0F;
    /// Phase in radians at row 0.
    float phase_rad = 0.0F;
};

/// True when the parameters are finite with a positive wavelength and the size is a valid NV12 size.
bool sine_warp_supported(uint32_t width, uint32_t height, const SineWarpParams& params);

/**
 * @brief EXAMPLE of a per-frame GPU operation, not calibrated rectification: a horizontal sine ripple.
 *
 * Output pixel (x, y) is the bilinear sample of the source at (x + amplitude * sin(2*pi*y/wavelength + phase), y);
 * a position outside the image gives the video-range black fill. The output has the source's size. Chroma is sampled
 * at the mapped position of its own luma-space location (even columns, half way between rows).
 */
cudaError_t sine_warp_nv12(const Nv12Planes& source,
                           uint32_t width,
                           uint32_t height,
                           const Nv12PlanesOut& destination,
                           const SineWarpParams& params,
                           cudaStream_t stream);

/**
 * @brief The sine warp as a GpuStep: the template to copy for a step that computes its mapping per pixel.
 *
 * A step whose mapping comes from a table is RectifyStep in rectify.hpp, which does lens rectification: it uploads
 * the table in prepare(), frees it in its destructor and changes the picture size. Either way a stream shrunk by
 * `--stream NAME=TRACK:DIV` is shrunk after the steps, so a step never sees the shrunk size. This step's fill is
 * video-range black whatever the range; a step whose fill follows the range overrides set_full_range(), as
 * RectifyStep does.
 */
class SineWarpStep final : public GpuStep
{
public:
    explicit SineWarpStep(const SineWarpParams& params = {}) : m_params(params)
    {
    }

    const char* name() const override
    {
        return "sine-warp";
    }

    std::string prepare(const ImageSize& input) override
    {
        m_size = input; // remembered: enqueue() gets planes only, the size is known here
        return sine_warp_supported(input.width, input.height, m_params) ?
                   std::string() :
                   "the picture size must be even and the warp parameters finite with a positive wavelength";
    }

    cudaError_t enqueue(const Nv12Planes& in, const Nv12PlanesOut& out, cudaStream_t stream) override
    {
        return sine_warp_nv12(in, m_size.width, m_size.height, out, m_params, stream);
    }

private:
    SineWarpParams m_params;
    ImageSize m_size;
};

} // namespace camera_bridge
