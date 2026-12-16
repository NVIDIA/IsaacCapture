// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "types.hpp"
#include "unique_fd.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace core::camera
{

// One camera as the configuration names it.
struct CameraConfig
{
    std::string id; // the group readers ask for
    std::string backend; // the backend, and so the plugin, that opens it
    std::map<std::string, std::string> options; // the backend's own settings
    // A file with the lens and the pose of the camera's streams (calibration.hpp), or nothing.
    // The plugin reads it, whichever the backend; a backend never does.
    std::string calibration;
};

// A free slot of one stream, for the next image. Which of the two is set follows the stream's
// kind of memory.
struct WritableImage
{
    std::uint32_t slot = 0;
    std::span<std::byte> data; // host memory
    CudaAddress cuda = 0; // CUDA memory: where the slot starts on the stream's device
};

/**
 * @brief Where a camera's frames go: the pools of its streams and the way to publish into
 * them. Safe to call from the camera's capture thread while readers come and go.
 *
 * A camera gets the slot for an image in one of two ways, and uses one of them throughout:
 * - acquire(): the library hands out a free slot and the camera writes the image into it.
 * - claim(): an SDK that is given its buffers up front says which one it filled. The camera
 *   asks to be told which slots are free (on_slot_free()), hands the memory of each one it
 *   is told of to the SDK (slot_memory(), slot_cuda_memory(), slot_dmabuf()), and names the
 *   slot the SDK filled with claim().
 */
class FrameOutput
{
public:
    using SlotFreeCallback = std::function<void(std::size_t stream, std::uint32_t slot)>;

    virtual ~FrameOutput() = default;

    /**
     * @brief A free slot of one stream to write the next image into.
     * @return Nothing when every slot is in use: drop the frame, and abandon() what was already
     * acquired for it.
     * @throws std::logic_error after on_slot_free(): that camera names its slots with claim().
     * Also for a stream in dmabuf memory, whose buffers are filled by the SDK they are handed to.
     */
    virtual std::optional<WritableImage> acquire(std::size_t stream) = 0;

    // The slots of one stream's pool, and the memory of one of them: host memory, where the
    // slot starts on the stream's device for CUDA memory, or the slot's buffer as a DMA-BUF
    // for dmabuf memory, which a Jetson's libraries take (NvBufSurfaceFromFd). The memory
    // stays where it is, and the descriptor open, for as long as the output exists, so an SDK
    // can be given it once. Each throws std::logic_error for a stream in another kind of memory.
    virtual std::uint32_t slot_count(std::size_t stream) const = 0;
    virtual std::span<std::byte> slot_memory(std::size_t stream, std::uint32_t slot) = 0;
    virtual CudaAddress slot_cuda_memory(std::size_t stream, std::uint32_t slot) = 0;
    virtual int slot_dmabuf(std::size_t stream, std::uint32_t slot) = 0;

    /**
     * @brief Say that the SDK filled this slot.
     * @throws std::invalid_argument if a reader or the newest frame set still holds the slot:
     * the SDK was handed a buffer that was not free.
     */
    virtual void claim(std::size_t stream, std::uint32_t slot) = 0;

    /**
     * @brief Be told which slots are free, so that their buffers are with the SDK: once for
     * each slot that is free now, before this returns, and from then on whenever a published
     * slot is held by no reader and is no longer the newest frame set's. A camera that comes
     * back finds some slots still with readers; it is told of those as they are given back.
     * Called with no lock of the library held, on the thread that let go of the slot last:
     * the library's own when a reader gave a frame set back or went away, the camera's from
     * inside publish() when a newer frame set took its place. Set it when the camera starts,
     * before the first claim() and while the SDK has no buffer. It is still called after
     * stop(), for what readers give back while the plugin stops: a camera whose SDK has
     * stopped does nothing with the slot. A camera that is started again sets it again and
     * is told of every free slot afresh, the ones it had claimed and not published among
     * them: it forgets what it was told before.
     */
    virtual void on_slot_free(SlotFreeCallback callback) = 0;

    // Gives back a slot from acquire() or claim() that will not be published. The callback is
    // not called for it: a camera that claimed the slot has its buffer in hand.
    virtual void abandon(std::size_t stream, std::uint32_t slot) = 0;

    /**
     * @brief Publish one frame set: images[i] is stream i's, in a slot from acquire() or
     * claim(). Publishing says the images are complete, and readers may look at them from
     * this moment on: call it once everything that writes them has finished. For CUDA memory
     * that is after the device has finished the writes, not after they were queued.
     * @param images each with its slot and its capture's number in device_frame_id, which a
     * capture that is dropped keeps (see ImageInfo).
     * @param timeline capture_ns and sdk_ready_ns, on the host's monotonic clock.
     * @return The frame set's sequence number.
     */
    virtual std::uint64_t publish(std::span<const ImageInfo> images, const FrameTimeline& timeline) = 0;

    /**
     * @brief Hand over samples of the camera's inertial sensor, the oldest first, as they
     * come. Readers have them at once, and each frame set tells its readers how many had
     * come when it was published. From one thread at a time, which need not be the one that
     * publishes.
     * @throws std::logic_error for a camera that described no inertial sensor.
     */
    virtual void add_imu(std::span<const ImuSample> samples) = 0;

    /**
     * @brief Say that the camera restarted. Readers see a new generation, and nothing from
     * before the restart is handed out any more. Frame sets readers still hold stay theirs,
     * and their slots out of use, until they are given back.
     */
    virtual void restart() = 0;
};

/**
 * @brief One configured camera: one or more streams captured together. A plugin's backend
 * implements this for its SDK.
 */
class CameraSource
{
public:
    virtual ~CameraSource() = default;

    /**
     * @brief What the camera publishes: the group, its streams and the size of a slot. A
     * stream's slot_count may be left 0 to take the plugin's pool size. A stream in CUDA
     * memory names its device (cuda_device_uuid() in cuda_pool.hpp); one in dmabuf memory is
     * laid out by the board's allocator (describe_dmabuf_stream() in dmabuf_pool.hpp), or by
     * the camera's own buffers where it brings them (own_dmabufs()). A stream says what the
     * camera knows of its lens and of where the sensor is, and the group says whether the
     * camera has an inertial sensor, whose samples then go to add_imu().
     */
    virtual GroupDescription describe() const = 0;

    /**
     * @brief Slots the camera needs for itself, on top of the readers' and the newest frame
     * set's: one to write the next image into, more for an SDK that keeps several captures in
     * flight. Readers are never given so many slots that the camera is left with fewer.
     */
    virtual std::uint32_t backend_reserve() const
    {
        return 1;
    }

    /**
     * @brief The buffers of a stream in dmabuf memory, from a camera whose SDK fills only
     * buffers it allocated itself: one DMA-BUF for each of the stream's `slot_count` slots, in
     * slot order, each a copy (dup) for the library to keep. Such a camera describes the
     * stream from one of its buffers (describe_dmabuf_stream() with a descriptor). Asked when
     * the camera is first published. A camera that comes back is not asked: its readers
     * still read the buffers it left with, so it captures into those.
     * @return Nothing, which is the default, for a stream whose buffers the library allocates.
     */
    virtual std::vector<UniqueFd> own_dmabufs(std::size_t stream, std::uint32_t slot_count)
    {
        static_cast<void>(stream);
        static_cast<void>(slot_count);
        return {};
    }

    // Start capturing into `output`, on a thread of the source's own.
    virtual void start(FrameOutput& output) = 0;

    // Stop capturing. The output is not called once this has returned. Also called for a
    // source that did not start, when another camera of the plugin failed to; it then does nothing.
    virtual void stop() = 0;

    /**
     * @brief Whether the camera is gone: unplugged, or no longer answering. The plugin then
     * stops this source and lets go of it, and opens the camera again when it is back. Sources
     * that share what the SDK has open say so together, so that it is opened again for them all.
     */
    virtual bool lost() const
    {
        return false;
    }
};

// What became of one camera in Backend::open: its source, or why it is not there to be opened.
struct OpenedCamera
{
    std::unique_ptr<CameraSource> source;
    std::string absent; // for a camera without a source: the reason, as the SDK gave it
};

// One camera SDK as its plugin sees it. A camera plugin has exactly one: the vendor's capture
// code fills this in and hands it to run_camera_plugin().
struct Backend
{
    // What a camera's configuration names in `backend:`, and the plugin's instance name unless
    // it is given another: letters, digits, '-' and '_'.
    std::string name;
    std::string description; // a phrase without a full stop; --help shows it after the backend's name

    // Opens the cameras it is given, all in one call, and returns one entry per camera in the
    // same order. What the SDK has open belongs to the backend, not to a camera: an SDK that
    // serves several cameras from one object, or keeps state for the whole process, opens it
    // once here and lets the sources it returns share it. Throws std::invalid_argument for
    // options the backend does not accept.
    //
    // A camera that is not there to be opened (not plugged in, held by another process) gets
    // an entry without a source, with the reason. The plugin serves the others and calls this
    // again for the ones that are missing, every few seconds for as long as it runs: with the
    // cameras that were never there and those whose source said they were lost. So the call
    // returns promptly for a camera that is not there, and does not log.
    std::function<std::vector<OpenedCamera>(std::span<const CameraConfig>)> open;

    // The cameras of this backend that are plugged in, each ready to be opened. Left empty by
    // a backend that has nothing to look for.
    std::function<std::vector<CameraConfig>()> discover = {};
};

} // namespace core::camera
