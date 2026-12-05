// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "types.hpp"
#include "unique_fd.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace core::camera
{

/**
 * @brief Why this process cannot use dmabuf memory. The buffers are made and read with a
 * Jetson's buffer library: the library was built without its headers, or it is not
 * installed, as on any other machine.
 * @return The reason, or nothing when dmabuf memory can be used.
 */
std::string dmabuf_unavailable();

/**
 * @brief Fill in what the board's allocator decides for a stream in dmabuf memory. From the
 * stream's pixel format, size and layout come its planes, the size of a slot and, for a
 * buffer in blocks, the block heights; `memory` is set too. A camera calls it for each such
 * stream it describes.
 * @throws std::runtime_error when dmabuf memory cannot be used, or the board has no buffer
 * of this format, size and layout.
 */
void describe_dmabuf_stream(StreamDescription& stream);

/**
 * @brief The same for a camera that brings its buffers, as one whose SDK fills only buffers
 * it allocated itself does: what the board says of one of them. The buffer decides the
 * stream's layout too.
 * @param descriptor The buffer's DMA-BUF as the board's library names it (an NvBufSurface's
 * `bufferDesc`), in the process that has the buffer.
 * @throws std::invalid_argument when the buffer is not an image of the stream's size.
 * @throws std::runtime_error when dmabuf memory cannot be used, the descriptor is not a
 * buffer of the board's, or the buffer has other planes than the stream's pixel format.
 */
void describe_dmabuf_stream(StreamDescription& stream, int descriptor);

/**
 * @brief The EGL display that dmabuf memory uses in this process, started on first use: the
 * board's default one where a display server gives it, else the display of the GPU itself.
 * A buffer reaches CUDA as an EGL image on this display. A camera SDK that takes its buffers
 * as EGL images is told this one, so that a process starts EGL in one place.
 * @return The display, an `EGLDisplay`. It is the process's and is never terminated.
 * @throws std::runtime_error when dmabuf memory cannot be used, or EGL cannot be started.
 */
void* dmabuf_display();

/**
 * @brief A stream's slots as hardware buffers, one per slot, each a DMA-BUF. The buffers
 * are a Jetson's (NvBufSurface), which is where this memory is built in.
 *
 * The process that creates the pool hands the buffers to what fills them: a camera SDK
 * that captures into buffers it is given, or CUDA. Any process that is sent the descriptors
 * reads the buffers where they are, and so do the board's encoder and image hardware. A
 * buffer lives until the pool and every view of it are gone.
 *
 * A pool is also made of buffers a camera brings, for an SDK that fills only buffers it
 * allocated itself. Readers see no difference.
 */
class DmabufPool
{
public:
    /**
     * @param stream As describe_dmabuf_stream() left it, with its slot count.
     * @throws std::invalid_argument for an empty pool, or a stream described in another way
     * than the allocator's.
     * @throws std::runtime_error when dmabuf memory cannot be used or a buffer cannot be had.
     */
    explicit DmabufPool(const StreamDescription& stream);

    /**
     * @brief A pool of buffers a camera brings.
     * @param stream As describe_dmabuf_stream() left it for one of the buffers, with its slot
     * count.
     * @param descriptors One per slot, in slot order: copies of the buffers' own descriptors
     * (dup), which the pool keeps.
     * @throws std::invalid_argument for an empty pool, a number of descriptors other than the
     * stream's slots, or a descriptor that holds less than a slot.
     * @throws std::runtime_error when dmabuf memory cannot be used.
     */
    DmabufPool(const StreamDescription& stream, std::vector<UniqueFd> descriptors);
    ~DmabufPool();

    DmabufPool(const DmabufPool&) = delete;
    DmabufPool& operator=(const DmabufPool&) = delete;

    std::uint32_t slot_count() const;

    /**
     * @brief The DMA-BUF of one slot, to send to another process or to hand to the board's
     * libraries (NvBufSurfaceFromFd). The pool keeps owning it. Of a buffer a camera brought
     * it is the pool's copy, which the board's libraries do not know: that camera has the
     * buffer itself.
     * @throws std::out_of_range for a slot the pool does not have.
     */
    int descriptor(std::uint32_t slot) const;

    /**
     * @brief Where one plane of a slot starts on the board's GPU, for what fills a buffer
     * through CUDA. The buffers are given to CUDA when this is first asked, so a pool whose
     * camera hands them to its SDK starts no CUDA.
     * @throws std::out_of_range for a slot or a plane the pool does not have.
     * @throws std::logic_error for buffers in blocks, which CUDA has no address for, and for
     * buffers a camera brought, which its SDK fills.
     * @throws std::runtime_error when CUDA cannot be used.
     */
    CudaAddress cuda_plane(std::uint32_t slot, std::uint32_t plane);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/**
 * @brief Another process's view of a DmabufPool, made from the descriptors it was sent. A
 * DMA-BUF cannot be sealed, so what keeps a reader from writing is that the view gives it
 * no way to: the planes are given to CUDA for reading only.
 */
class DmabufPoolView
{
public:
    /**
     * @param descriptors One per slot, in slot order.
     * @param stream As the pool's stream is described.
     * @throws std::invalid_argument for a number of descriptors other than the stream's
     * slots, or a descriptor that holds less than a slot.
     * @throws std::runtime_error when dmabuf memory cannot be used, a descriptor is not a
     * buffer as the stream describes it, or, for buffers in rows, CUDA cannot be used.
     */
    DmabufPoolView(std::vector<UniqueFd> descriptors, const StreamDescription& stream);
    ~DmabufPoolView();

    DmabufPoolView(DmabufPoolView&& other) noexcept;
    DmabufPoolView& operator=(DmabufPoolView&& other) noexcept;
    DmabufPoolView(const DmabufPoolView&) = delete;
    DmabufPoolView& operator=(const DmabufPoolView&) = delete;

    std::uint32_t slot_count() const;

    /**
     * @brief This process's DMA-BUF of one slot, for the board's libraries
     * (NvBufSurfaceFromFd). The view keeps owning it.
     * @throws std::out_of_range for a slot the pool does not have.
     */
    int descriptor(std::uint32_t slot) const;

    // The index, in this process, of the device the buffers are on.
    std::uint32_t device_index() const;

    /**
     * @brief Where one plane of a slot starts on the board's GPU.
     * @throws std::out_of_range for a slot or a plane the pool does not have.
     * @throws std::logic_error for buffers in blocks, which CUDA has no address for.
     */
    CudaAddress cuda_plane(std::uint32_t slot, std::uint32_t plane) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace core::camera
