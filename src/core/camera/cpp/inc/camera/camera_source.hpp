// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "types.hpp"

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
 *   hands the slots' memory to the SDK before capturing (slot_count(), slot_memory()), asks
 *   to be told when a slot is free again (on_slot_free()), and names slots with claim().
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
     */
    virtual std::optional<WritableImage> acquire(std::size_t stream) = 0;

    // The slots of one stream's pool, and the memory of one of them: host memory, or where the
    // slot starts on the stream's device. The memory stays where it is for as long as the
    // output exists, so an SDK can be given it once. Each throws std::logic_error for a stream
    // in the other kind of memory.
    virtual std::uint32_t slot_count(std::size_t stream) const = 0;
    virtual std::span<std::byte> slot_memory(std::size_t stream, std::uint32_t slot) = 0;
    virtual CudaAddress slot_cuda_memory(std::size_t stream, std::uint32_t slot) = 0;

    /**
     * @brief Say that the SDK filled this slot.
     * @throws std::invalid_argument if a reader or the newest frame set still holds the slot:
     * the SDK was handed a buffer that was not free.
     */
    virtual void claim(std::size_t stream, std::uint32_t slot) = 0;

    /**
     * @brief Be told when a published slot is held by no reader and is no longer the newest
     * frame set's, so that its buffer can go back to the SDK. Called with no lock of the
     * library held, on the thread that let go of the slot last: the library's own when a
     * reader gave a frame set back or went away, the camera's from inside publish() when a
     * newer frame set took its place. Set it before the first claim().
     */
    virtual void on_slot_free(SlotFreeCallback callback) = 0;

    // Gives back a slot from acquire() or claim() that will not be published.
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
     * memory names its device (cuda_device_uuid() in cuda_pool.hpp). A stream says what the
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

    // Start capturing into `output`, on a thread of the source's own.
    virtual void start(FrameOutput& output) = 0;

    // Stop capturing. The output is not called once this has returned. Also called for a
    // source that did not start, when another camera of the plugin failed to; it then does nothing.
    virtual void stop() = 0;
};

// One camera SDK as its plugin sees it. A camera plugin has exactly one: the vendor's capture
// code fills this in and hands it to run_camera_plugin().
struct Backend
{
    // What a camera's configuration names in `backend:`, and the plugin's instance name unless
    // it is given another: letters, digits, '-' and '_'.
    std::string name;
    std::string description; // a phrase without a full stop; --help shows it after the backend's name

    // Opens the cameras the configuration names for this backend, all in one call, and returns
    // one source per camera in the same order. What the SDK has open belongs to the backend,
    // not to a camera: an SDK that serves several cameras from one object, or keeps state for
    // the whole process, opens it once here and lets the sources it returns share it. Throws
    // std::invalid_argument for options the backend does not accept.
    std::function<std::vector<std::unique_ptr<CameraSource>>(std::span<const CameraConfig>)> open;

    // The cameras of this backend that are plugged in, each ready to be opened. Left empty by
    // a backend that has nothing to look for.
    std::function<std::vector<CameraConfig>()> discover = {};
};

} // namespace core::camera
