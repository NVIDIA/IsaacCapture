// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "gpu_step.hpp"

#include <remap_table/remap_table.hpp>

namespace camera_bridge
{

/**
 * @brief Queues the remap of one NV12 picture through a table held in device memory.
 *
 * `source` has the table's source size and `destination` its output size. Every output byte is written: the sample
 * the table names, bilinear, or black in the picture's range where it names none. Returns the CUDA status of the
 * launches, or cudaErrorInvalidValue without a table.
 */
cudaError_t rectify_nv12(const Nv12Planes& source,
                         const Nv12PlanesOut& destination,
                         const RemapTableView& tables,
                         bool full_range,
                         cudaStream_t stream);

/**
 * @brief Lens rectification as a table-driven remap, created by `--gpu-step rectify=PATH`.
 *
 * PATH is a remap table file that a separate planning tool writes with undistortion, crop and resize folded in; the
 * step interprets no lens model or calibration file. The file is read in prepare(), so a missing or refused file, or
 * a table made for another picture size, is reported with the stream it is for. output_size() is the table's output
 * size and is empty until prepare() has succeeded, which is the order the pipeline calls them in.
 */
class RectifyStep final : public GpuStep
{
public:
    explicit RectifyStep(std::string table_path);
    ~RectifyStep() override;
    RectifyStep(const RectifyStep&) = delete;
    RectifyStep& operator=(const RectifyStep&) = delete;

    const char* name() const override
    {
        return "rectify";
    }

    void set_full_range(bool full_range) override
    {
        m_full_range = full_range;
    }

    ImageSize output_size(const ImageSize& input) const override;

    std::string prepare(const ImageSize& input) override;

    cudaError_t enqueue(const Nv12Planes& in, const Nv12PlanesOut& out, cudaStream_t stream) override;

private:
    void release();

    std::string m_path;
    bool m_full_range = false;
    // Device copies of the table, uploaded by prepare() and freed by the destructor.
    RemapEntry* m_luma = nullptr;
    RemapEntry* m_chroma = nullptr;
    RemapSize m_source;
    RemapSize m_output;
};

} // namespace camera_bridge
