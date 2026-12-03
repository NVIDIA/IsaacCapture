// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/gpu_ops/rectify.hpp"

#include "inc/gpu_ops/rectify_grid.hpp"

#include <utility>

namespace camera_bridge
{

RectifyStep::RectifyStep(std::string table_path) : m_path(std::move(table_path))
{
}

RectifyStep::~RectifyStep()
{
    release();
}

void RectifyStep::release()
{
    // Nothing is asked of CUDA for a step that uploaded nothing: one is made and dropped before any device is
    // chosen, to check the command line.
    if (m_luma != nullptr)
        cudaFree(m_luma);
    if (m_chroma != nullptr)
        cudaFree(m_chroma);
    m_luma = nullptr;
    m_chroma = nullptr;
    m_source = {};
    m_output = {};
}

ImageSize RectifyStep::output_size(const ImageSize& /*input*/) const
{
    return { m_output.width, m_output.height };
}

std::string RectifyStep::prepare(const ImageSize& input)
{
    release();
    RemapTable table;
    const std::string refused = load_remap_table(m_path, table);
    if (!refused.empty())
        return refused;
    const std::string file = "remap table '" + remap_table_name(m_path) + "'";
    // Both sizes: after a step that changes the size, the one this step receives is not the stream's.
    if (!(table.source == RemapSize{ input.width, input.height }))
        return file + " was made for a " + std::to_string(table.source.width) + "x" +
               std::to_string(table.source.height) + " picture, not the " + std::to_string(input.width) + "x" +
               std::to_string(input.height) + " one this step receives";
    if (!rectify_output_fits_grid(table.output.width, table.output.height))
        return file + " has a " + std::to_string(table.output.width) + "x" + std::to_string(table.output.height) +
               " output, above the " + std::to_string(kRectifyMaxOutputWidth) + "x" +
               std::to_string(kRectifyMaxOutputHeight) + " this step can produce";
    const size_t luma_bytes = table.luma.size() * sizeof(RemapEntry);
    const size_t chroma_bytes = table.chroma.size() * sizeof(RemapEntry);
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&m_luma), luma_bytes);
    if (status == cudaSuccess)
        status = cudaMalloc(reinterpret_cast<void**>(&m_chroma), chroma_bytes);
    if (status == cudaSuccess)
        status = cudaMemcpy(m_luma, table.luma.data(), luma_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess)
        status = cudaMemcpy(m_chroma, table.chroma.data(), chroma_bytes, cudaMemcpyHostToDevice);
    // The copies are on the default stream and frames run on another, which does not wait for it: wait here, so no
    // frame can be remapped through a table that is still being written.
    if (status == cudaSuccess)
        status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess)
    {
        release();
        return "cannot put " + file + " on the GPU: " + cudaGetErrorString(status);
    }
    m_source = table.source;
    m_output = table.output;
    return {};
}

cudaError_t RectifyStep::enqueue(const Nv12Planes& in, const Nv12PlanesOut& out, cudaStream_t stream)
{
    return rectify_nv12(in, out, { m_luma, m_chroma, m_source, m_output }, m_full_range, stream);
}

} // namespace camera_bridge
