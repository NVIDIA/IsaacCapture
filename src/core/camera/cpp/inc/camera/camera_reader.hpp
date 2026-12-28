// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "types.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace core::camera
{

namespace detail
{
class ReaderState;
struct ImuSamples;
}

/**
 * @brief A reader could not be opened or cannot go on: no plugin publishes the group or
 * answers on the endpoint, the plugin refused the reader, or it sent something a reader cannot
 * use.
 */
class CameraReaderError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/**
 * @brief The camera plugin closed the connection or is gone.
 */
class CameraDisconnected : public CameraReaderError
{
public:
    using CameraReaderError::CameraReaderError;
};

/** @brief The group is not published yet, or the plugin that was named is not running; see open(). */
class CameraGroupNotPublished : public CameraReaderError
{
public:
    using CameraReaderError::CameraReaderError;
};

/**
 * @brief next() was called by a reader that already holds as many frame sets as its window.
 * Give one back first, or open the reader with a larger window.
 */
class CameraWindowExhausted : public std::logic_error
{
public:
    using std::logic_error::logic_error;
};

// One group a plugin publishes, as list() reports it.
struct GroupListing
{
    GroupDescription group; // the id only, when `unsupported` is set

    // Why this build cannot read the group, for one that uses a pixel format or a
    // kind of memory added after it; empty for a group it can open.
    std::string unsupported;

    std::string endpoint; // the socket path of the plugin that publishes the group
};

// Which camera plugin to read from: one of the two, or neither. Left empty, the reader looks
// through this user's camera plugins.
struct PluginLocation
{
    std::string endpoint; // the plugin's socket path
    std::string instance; // the plugin's instance name, for its endpoint in the user's endpoint directory
};

/**
 * @brief One image of a frame set. The memory is the plugin's pool, mapped read-only, and
 * stays as it is for as long as the FrameSet the view came from is held. It is host memory
 * (`data`, plane()) or on a GPU (cuda_plane()); stream->on_gpu() says which. An image in
 * dmabuf memory is also a hardware buffer of this process (`dmabuf`).
 */
struct ImageView
{
    const StreamDescription* stream = nullptr; // what the bytes are; owned by the reader
    ImageInfo info;
    std::span<const std::byte> data; // host memory: the whole slot

    // On a GPU: where each plane starts on the device, and that device's index in this
    // process. Planes have an address each because not every kind of GPU memory maps a slot as
    // one range. Hold the frame set until the device has finished every read that was queued
    // on it: giving it back lets the camera write the slot again.
    std::array<CudaAddress, MAX_PLANES_PER_IMAGE> cuda_planes = {};
    std::uint32_t cuda_device_index = 0;

    // Dmabuf memory: the image's buffer as a DMA-BUF of this process, which a Jetson's
    // encoder and image hardware take as it is (NvBufSurfaceFromFd); -1 otherwise. It is the
    // reader's and stays open while the reader or a frame set of it exists. A buffer in
    // blocks (stream->dmabuf_layout) has this and no addresses.
    int dmabuf = -1;

    /**
     * @brief The bytes of one plane of a pixel image in host memory, from its first row to the
     * end of its last. Rows are stream->planes[index].stride_bytes apart.
     * @throws std::out_of_range for a plane the image does not have.
     * @throws std::logic_error for an image on a GPU.
     */
    std::span<const std::byte> plane(std::uint32_t index) const;

    /**
     * @brief Where one plane of a pixel image on a GPU starts on the device, as a CUDA address.
     * Rows are stream->planes[index].stride_bytes apart.
     * @throws std::out_of_range for a plane the image does not have.
     * @throws std::logic_error for an image in host memory, or in a dmabuf in blocks.
     */
    CudaAddress cuda_plane(std::uint32_t index) const;
};

/**
 * @brief One frame set, held for this reader: the plugin does not reuse its slots until the
 * object is destroyed or release() is called, also when the reader it came from is gone
 * first. Hold at most as many as the reader's window.
 */
class FrameSet
{
public:
    FrameSet(FrameSet&& other) noexcept;
    FrameSet& operator=(FrameSet&& other) noexcept;
    FrameSet(const FrameSet&) = delete;
    FrameSet& operator=(const FrameSet&) = delete;
    ~FrameSet();

    std::uint64_t sequence() const
    {
        return m_event.sequence;
    }

    // Restarts of the camera since the plugin began publishing the group.
    std::uint32_t generation() const
    {
        return m_event.generation;
    }

    // Frame sets published since the previous one this reader was given, and not given to it.
    std::uint32_t skipped() const
    {
        return m_event.skipped;
    }

    const FrameTimeline& timeline() const
    {
        return m_event.timeline;
    }

    std::size_t image_count() const
    {
        return m_event.image_count;
    }

    /**
     * @brief The image of one stream, in the order of the group's streams.
     * @throws std::out_of_range for a stream the group does not have.
     * @throws std::logic_error after release().
     */
    ImageView image(std::size_t stream) const;

    /**
     * @brief The samples of the camera's inertial sensor that go with this frame set, the
     * oldest first: those that had come when it was published, after the ones of the frame set
     * this reader was given before. The first frame set of a reader has none. They are not
     * part of what release() gives back.
     *
     * Fewer than imu_count() come back when the reader was away for longer than the plugin
     * keeps samples: the oldest are gone. None for a camera without an inertial sensor.
     */
    std::vector<ImuSample> imu() const;

    // How many samples go with this frame set, whether or not all of them can still be had.
    std::uint64_t imu_count() const
    {
        return m_event.imu_count - m_imu_begin;
    }

    // The number of the first sample after this frame set's, which is where
    // CameraReader::imu() reads on from.
    std::uint64_t imu_end() const
    {
        return m_event.imu_count;
    }

    // Gives the frame set back before the object is destroyed. Its views are no longer valid:
    // give it back only when nothing reads them any more.
    void release() noexcept;

private:
    friend class CameraReader;
    FrameSet(std::shared_ptr<detail::ReaderState> state, const FrameEvent& event, std::uint64_t imu_begin);

    std::shared_ptr<detail::ReaderState> m_state;
    FrameEvent m_event;
    std::shared_ptr<const detail::ImuSamples> m_imu; // empty for a camera without an inertial sensor
    std::uint64_t m_imu_begin = 0; // the number of the first sample that goes with this frame set
};

/**
 * @brief Reads one group of cameras from the camera plugin that publishes it.
 *
 * @code
 * CameraReader reader = CameraReader::open("head");
 * while (auto frames = reader.next(std::chrono::seconds(1)))
 * {
 *     std::span<const std::byte> left = frames->image(0).data;
 * }
 * @endcode
 */
class CameraReader
{
public:
    /**
     * @brief What is published, including groups this build cannot read: by the plugin the
     * location names or, with an empty location, by every camera plugin of this user that
     * says what it publishes, in the order of their socket paths; one that does not answer or
     * refuses this reader is left out. No plugin running gives an empty list.
     * @throws CameraReaderError if the plugin that was named does not answer or refuses this
     * reader, or the user's endpoint directory cannot be read.
     */
    static std::vector<GroupListing> list(const PluginLocation& plugin = {});

    /**
     * @brief Subscribe to one group. A reader for a second group is a second CameraReader.
     *
     * With an empty location the reader finds the plugin: it asks each camera plugin of this
     * user what it publishes and reads the group from the one that publishes it. A plugin that
     * is still starting is passed over at once, and one that does not say what it publishes
     * after a short wait at most. A plugin that was named is asked what it publishes first.
     *
     * @throws CameraGroupNotPublished if no plugin that answers publishes the group, or the plugin
     * that was named is not running or does not publish it. Opening again is how to wait for it.
     * @throws CameraReaderError if the plugin that was named does not answer, more than one
     * publishes the group, the plugin refuses the subscription, or what it answers is not the
     * group that was asked for in a form this build can read; the message says why.
     */
    static CameraReader open(const std::string& group,
                             const ReaderOptions& options = {},
                             const PluginLocation& plugin = {});

    CameraReader(CameraReader&& other) noexcept;
    CameraReader& operator=(CameraReader&& other) noexcept;
    CameraReader(const CameraReader&) = delete;
    CameraReader& operator=(const CameraReader&) = delete;
    ~CameraReader();

    const GroupDescription& group() const;

    /**
     * @brief The samples of the camera's inertial sensor from number `from` on, the oldest
     * first, up to the newest there is: for a reader that wants them between frame sets.
     * FrameSet::imu_end() is where a frame set's samples end. Safe from any thread. None
     * for a camera without an inertial sensor.
     */
    std::vector<ImuSample> imu(std::uint64_t from) const;

    /**
     * @brief Wait up to `timeout` for a frame set.
     *
     * With newest order the call asks the plugin, which holds the newest frame set there is at
     * that moment, or the next one published: a reader that was busy gets what the camera saw
     * last, not what it saw when the reader stopped. A frame set that arrived for an earlier
     * call that had stopped waiting is given back and exchanged for the newest; that exchange
     * usually takes well under a millisecond and may outlast a short timeout by up to 20 ms.
     * With in order the plugin sends every frame set and this returns the next.
     *
     * @return The frame set, or nothing on timeout.
     * @throws CameraWindowExhausted if the reader already holds its window's worth.
     * @throws CameraDisconnected if the plugin is gone.
     * @throws CameraReaderError if the plugin sent something a reader cannot use.
     */
    std::optional<FrameSet> next(std::chrono::milliseconds timeout);

    /**
     * @brief Becomes readable when a frame set may be waiting; for waiting on several readers
     * at once. A newest-order reader is sent a frame set only after next() asked for one, so
     * call next() first, with a timeout of zero, and again when the descriptor is readable.
     */
    int descriptor() const;

private:
    explicit CameraReader(std::shared_ptr<detail::ReaderState> state);

    std::shared_ptr<detail::ReaderState> m_state;
};

} // namespace core::camera
