// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace core::camera
{

// A group publishes one image per stream, all captured together.
inline constexpr std::size_t MAX_STREAMS_PER_GROUP = 8;
inline constexpr std::uint32_t MAX_SLOTS_PER_STREAM = 64;

// Larger than any image, and small enough that no size worked out from a
// description can wrap.
inline constexpr std::uint64_t MAX_SLOT_BYTES = std::uint64_t{ 1 } << 32;

// Marks a time that is not known. A frame set's timeline is in nanoseconds on the host's
// monotonic clock; an image's device_time_ns is in its SDK's clock.
inline constexpr std::int64_t TIME_UNKNOWN = -1;

enum class PixelFormat : std::uint32_t
{
    BGRA8 = 1,
    RGBA8 = 2,
    NV12 = 3,
    GRAY8 = 4,
    // Luma for every pixel and chroma for every two side by side, in one plane: Y0 U Y1 V.
    // What USB cameras deliver uncompressed, also known as YUY2. A row of an odd width ends
    // with a whole pair.
    YUYV = 5,
};

// NV12 has two planes (luma, then interleaved chroma); the other formats have one.
inline constexpr std::size_t MAX_PLANES_PER_IMAGE = 2;

constexpr std::uint32_t plane_count_of(PixelFormat format)
{
    return format == PixelFormat::NV12 ? 2 : 1;
}

// Where one plane of an image sits inside a slot.
struct PlaneLayout
{
    std::uint32_t offset_bytes = 0;
    std::uint32_t stride_bytes = 0; // from the start of one row to the start of the next
};

// The pixels of one plane: the bytes one row holds, without padding, and the number of rows.
struct PlaneSize
{
    std::uint64_t row_bytes = 0;
    std::uint64_t rows = 0;
};

constexpr PlaneSize plane_size_of(PixelFormat format, std::uint32_t width, std::uint32_t height, std::uint32_t plane)
{
    const std::uint64_t columns = width;
    const std::uint64_t rows = height;
    switch (format)
    {
    case PixelFormat::BGRA8:
    case PixelFormat::RGBA8:
        return { columns * 4, rows };
    case PixelFormat::GRAY8:
        return { columns, rows };
    case PixelFormat::YUYV:
        // Four bytes for every two pixels.
        return { (columns + 1) / 2 * 4, rows };
    case PixelFormat::NV12:
        // Luma at full size, then one interleaved chroma pair per two by two pixels.
        return plane == 0 ? PlaneSize{ columns, rows } : PlaneSize{ (columns + 1) / 2 * 2, (rows + 1) / 2 };
    }
    return {};
}

// Where a stream's slots live, which tells a reader how to map them. The publisher tracks slots by
// index only and never touches their memory; each further kind is added with its pool.
enum class MemoryKind : std::uint32_t
{
    HOST = 1, // shared host memory
    CUDA = 2, // memory of one CUDA device (cuda_pool.hpp)
    DMABUF = 3, // a hardware buffer per slot, shared as a DMA-BUF: a Jetson's (dmabuf_pool.hpp)
};

// How a dmabuf stores an image: the two ways a Jetson's hardware buffers do.
enum class DmabufLayout : std::uint32_t
{
    ROWS = 1, // row after row, which CUDA has an address for ("pitch linear")
    BLOCKS = 2, // in blocks, which the board's encoder and image hardware read and nothing else ("block linear")
};

// Names a CUDA device in every process: the driver's UUID for it. All zero names none.
using CudaDeviceUuid = std::array<std::uint8_t, 16>;

// The address of a byte of device memory. It means something only on the device it belongs
// to, in that device's primary context, which is the context CuPy, PyTorch and most SDKs use.
using CudaAddress = std::uintptr_t;

// How a lens bends its image: which coefficients Intrinsics::distortion holds.
enum class DistortionModel : std::uint32_t
{
    UNKNOWN = 0, // a model this build does not know; the pinhole still holds
    NONE = 1, // an ideal pinhole, as a rectified image is
    OPENCV = 2, // OpenCV's: k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tx ty, as many as the lens has
    FISHEYE = 3, // OpenCV's fisheye model: k1 k2 k3 k4
};

inline constexpr std::size_t MAX_DISTORTION_COEFFICIENTS = 14;

// How a stream's pixels map to rays, for the image as it is published: a pinhole in pixels,
// and what the lens does to it. Pixels are counted as OpenCV counts them: the centre of the
// upper-left pixel is (0, 0).
struct Intrinsics
{
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    DistortionModel distortion_model = DistortionModel::NONE;
    std::vector<double> distortion; // the model's coefficients, in OpenCV's order
};

// How the values of a luma and chroma format such as NV12 or YUYV are to be read: which values are
// black and white. They mean nothing for an RGB or a gray format.
enum class ColorRange : std::uint32_t
{
    UNKNOWN = 0, // the camera does not say
    LIMITED = 1, // luma from 16 to 235, chroma from 16 to 240
    FULL = 2, // every value from 0 to 255
};

// The matrix that takes a luma and chroma image's values to RGB.
enum class ColorMatrix : std::uint32_t
{
    UNKNOWN = 0, // the camera does not say
    BT601 = 1,
    BT709 = 2,
    BT2020 = 3,
};

// How a sensor exposes an image.
enum class Shutter : std::uint32_t
{
    UNKNOWN = 0, // the camera does not say
    GLOBAL = 1, // every row over the same time
    ROLLING = 2, // row after row, each a little later than the one before
};

// The moment of a stream's exposure that a frame set's capture_ns marks. Of a rolling shutter
// it is the first row's exposure that is meant.
enum class CaptureMoment : std::uint32_t
{
    UNKNOWN = 0, // the camera does not say, or its time marks none of these
    EXPOSURE_START = 1,
    EXPOSURE_MIDDLE = 2,
    EXPOSURE_END = 3,
    READOUT_END = 4, // the last row has left the sensor
};

// A place and an orientation in a camera's reference frame, which the plugin's README names.
// Frames are optical ones: x to the right, y down, z forward.
struct Pose
{
    std::array<double, 3> position{}; // metres
    // A unit quaternion x y z w that turns the described frame into the reference frame.
    std::array<double, 4> orientation{ 0.0, 0.0, 0.0, 1.0 };
};

struct StreamDescription
{
    std::string id;
    PixelFormat pixel_format = PixelFormat::BGRA8;
    MemoryKind memory = MemoryKind::HOST;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t plane_count = 0;
    std::array<PlaneLayout, MAX_PLANES_PER_IMAGE> planes; // the same for every slot of the stream
    std::uint64_t slot_bytes = 0; // capacity of one slot
    std::uint32_t slot_count = 0;
    double frame_rate = 0.0; // configured or measured, not the sensor mode's maximum

    // CUDA memory only: the device the stream's pool is on.
    CudaDeviceUuid cuda_device = {};

    // Dmabuf memory only: how a slot's buffer stores the image, and for one in blocks the
    // height of a block in each plane, as a power of two. The board's allocator decides the
    // planes, the slot size and these heights (describe_dmabuf_stream() in dmabuf_pool.hpp).
    DmabufLayout dmabuf_layout = DmabufLayout::ROWS;
    std::array<std::uint32_t, MAX_PLANES_PER_IMAGE> block_height_log2 = {};

    // What the camera says of its lens, and where the sensor is in the camera's reference
    // frame. Each is empty when the camera says nothing.
    std::optional<Intrinsics> intrinsics;
    std::optional<Pose> pose;

    // What the camera says of its sensor: how it exposes an image, and which moment of that
    // exposure a frame set's capture_ns marks. Each is UNKNOWN when the camera does not say.
    Shutter shutter = Shutter::UNKNOWN;
    CaptureMoment capture_moment = CaptureMoment::UNKNOWN;

    // What the camera says of a luma and chroma image's values: their range, and the matrix
    // that takes them to RGB. Each is UNKNOWN when the camera does not say.
    ColorRange color_range = ColorRange::UNKNOWN;
    ColorMatrix color_matrix = ColorMatrix::UNKNOWN;

    // Whether the images are on a GPU, whichever kind of memory carries them there: a reader
    // then has device addresses for them (ImageView::cuda_plane), not host bytes. A Jetson
    // buffer in blocks is the exception: it has neither, and goes to the board's hardware as
    // it is (ImageView::dmabuf).
    constexpr bool on_gpu() const
    {
        return memory != MemoryKind::HOST;
    }

    // File descriptors a reader is sent for the stream's memory: one for a pool, one per slot
    // for memory that has a buffer per slot.
    constexpr std::uint32_t descriptor_count() const
    {
        return memory == MemoryKind::DMABUF ? slot_count : 1;
    }
};

// One sample of an inertial sensor: both instruments at one time. Its layout is what
// readers map (camera_protocol.fbs).
struct ImuSample
{
    std::int64_t time_ns = TIME_UNKNOWN; // on the host's monotonic clock, as a frame set's timeline
    std::int64_t device_time_ns = TIME_UNKNOWN; // the sensor's own time, as the SDK gave it
    std::array<float, 3> acceleration{}; // metres per second squared, in the sensor's frame
    std::array<float, 3> angular_velocity{}; // radians per second
};
static_assert(sizeof(ImuSample) == 40 && std::is_trivially_copyable_v<ImuSample>);

// The most samples a ring holds: about a minute at a thousand samples per second.
inline constexpr std::uint32_t MAX_IMU_SAMPLES = std::uint32_t{ 1 } << 16;

// The inertial sensor of a group's camera.
struct ImuDescription
{
    double rate = 0.0; // samples per second, configured or measured
    std::uint32_t capacity = 0; // samples the ring holds; left 0, the plugin sizes it for the rate
    std::optional<Pose> pose; // of the sensor in the camera's reference frame, when known
};

// One or more hardware-synchronised streams that are published as one frame set.
struct GroupDescription
{
    std::string id;

    // Names one run of the group: the same for every frame set from the moment the plugin
    // starts publishing it until that plugin ends. With a frame set's sequence it identifies a
    // capture for good. Left 0, Publisher::add_group draws one.
    std::uint64_t session_id = 0;

    std::vector<StreamDescription> streams;

    // Empty for a camera without an inertial sensor.
    std::optional<ImuDescription> imu;
};

/**
 * @brief Why a group cannot be published or read as described: sizes, the planes its pixel
 * format needs, strides and offsets against the slot, slot counts. For both sides of a
 * connection: what a backend declares and what a reader was sent.
 * @return The reason, or nothing when the description is usable.
 */
std::string problem_with(const GroupDescription& group);

// Why intrinsics are not a lens, as a phrase that follows the stream's name ("needs ...");
// nothing when they are usable. Part of the check above, and the one a calibration file's
// numbers get when the file is read.
std::string problem_with(const Intrinsics& intrinsics);

enum ImageFlag : std::uint32_t
{
    IMAGE_FLAG_SDK_WARNING = 1u << 0, // the camera SDK delivered the frame but flagged it as suspect
};

struct ImageInfo
{
    std::uint32_t slot = 0;
    std::uint32_t flags = 0; // ImageFlag bits

    // The capture's number, one more for each capture: the SDK's where it counts that way,
    // otherwise the backend's count of the captures the SDK handed over. A capture that is not
    // published keeps its number, so a gap between consecutive frame sets is what was dropped
    // before publication.
    std::uint64_t device_frame_id = 0;

    // The SDK's own time for this image, as it gave it, in a clock the plugin's README names.
    // An SDK that also gives a time on the host's clock has that one in capture_ns.
    std::int64_t device_time_ns = TIME_UNKNOWN;
};

// Where a frame set was at each step, so latency can be read off every frame.
struct FrameTimeline
{
    // When the sensors captured the frame set, where the backend can place that on the host
    // clock: one time for the group, whose streams are captured together. Which moment of the
    // exposure it marks is the SDK's, and is in each stream's description (capture_moment).
    std::int64_t capture_ns = TIME_UNKNOWN;
    std::int64_t sdk_ready_ns = TIME_UNKNOWN; // the SDK handed the frame to the backend
    std::int64_t published_ns = TIME_UNKNOWN; // set by Publisher::publish
    std::int64_t sent_ns = TIME_UNKNOWN; // set when the event is handed to a reader
};

struct FrameEvent
{
    std::uint64_t lease_id = 0; // this reader's hold on the frame set; return it with Publisher::release
    // The frame set's place among those the group published in this session; a capture that
    // was dropped before publication takes no number. The same for every reader, so readers
    // see gaps rather than a numbering of their own; a restart does not reset it.
    std::uint64_t sequence = 0;
    std::uint32_t generation = 0; // restarts of the camera within the session
    std::uint32_t skipped = 0; // frame sets this reader did not receive since its previous one
    std::uint32_t image_count = 0;
    FrameTimeline timeline;
    std::array<ImageInfo, MAX_STREAMS_PER_GROUP> images; // images[i] belongs to stream i
    std::uint64_t imu_count = 0; // samples the group's inertial sensor had written at publication
};

enum class DeliveryOrder
{
    DEFAULT, // NEWEST for a window of one, IN_ORDER otherwise
    NEWEST, // each time the reader asks it gets the newest frame set there is then, and skips older ones
    IN_ORDER, // the reader is sent every frame set in sequence while it keeps up
};

struct ReaderOptions
{
    std::uint32_t window = 1; // frame sets kept for this reader at a time, unread and held together
    DeliveryOrder order = DeliveryOrder::DEFAULT;
};

// The order a reader with these options gets: what it asked for, or the default for its window.
constexpr DeliveryOrder resolved_order(const ReaderOptions& options)
{
    if (options.order != DeliveryOrder::DEFAULT)
    {
        return options.order;
    }
    return options.window == 1 ? DeliveryOrder::NEWEST : DeliveryOrder::IN_ORDER;
}

} // namespace core::camera
