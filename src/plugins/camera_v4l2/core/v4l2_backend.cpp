// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_v4l2/v4l2_backend.hpp"

#include <camera/options.hpp>
#include <camera/unique_fd.hpp>
#include <linux/videodev2.h>
#include <log_bridge/logger.hpp>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <poll.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace plugins::camera_v4l2
{

using core::camera::Backend;
using core::camera::CameraConfig;
using core::camera::CameraSource;
using core::camera::FrameOutput;
using core::camera::FrameTimeline;
using core::camera::GroupDescription;
using core::camera::ImageInfo;
using core::camera::OpenedCamera;
using core::camera::OptionReader;
using core::camera::PixelFormat;
using core::camera::StreamDescription;
using core::camera::UniqueFd;
using core::camera::WritableImage;

namespace
{

constexpr const char* BACKEND_NAME = "v4l2";
constexpr const char* DEFAULT_DEVICE = "/dev/video0";

// The driver's buffers: one being filled, one waiting for the plugin, and two to spare for a
// copy that takes longer than a frame.
constexpr std::uint32_t DRIVER_BUFFERS = 4;

// A camera that streams and delivers nothing for this long is taken for gone.
constexpr int LOST_AFTER_SILENCE_MS = 2000;
// How long the camera's thread waits for a frame before it looks whether it was stopped.
constexpr int WAIT_STEP_MS = 100;

// What a frame of the driver holds, and so what the plugin publishes of it.
enum class Content
{
    GREY, // one byte a pixel: one gray8 stream
    PAIRS, // a stereo camera's: two bytes a pixel, the left image's and the right image's: two gray8 streams
    YUYV, // colour, four bytes for every two pixels: one yuyv stream
};

// A format of the driver that the plugin reads.
struct Format
{
    std::string_view name; // the option's value: the driver's name for the format, in lower case
    std::uint32_t fourcc;
    Content content;
};

// In the order a camera that names no format is given one: a stereo camera comes up as a
// stereo camera, and a colour camera in colour. The value of Y8I is spelt out because older
// kernel headers do not have it.
constexpr std::array<Format, 3> FORMATS = { {
    { "y8i", v4l2_fourcc('Y', '8', 'I', ' '), Content::PAIRS },
    { "yuyv", V4L2_PIX_FMT_YUYV, Content::YUYV },
    { "grey", V4L2_PIX_FMT_GREY, Content::GREY },
} };

// The bytes a row of `width` pixels takes in the driver's buffer, without padding.
constexpr std::size_t row_bytes_of(Content content, std::uint32_t width)
{
    return std::size_t{ width } * (content == Content::GREY ? 1 : 2);
}

// A camera that is not there to be opened, with the reason: the plugin leaves it out and
// looks for it again.
class CameraNotThere : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

std::int64_t now_ns()
{
    timespec time{};
    ::clock_gettime(CLOCK_MONOTONIC, &time);
    return static_cast<std::int64_t>(time.tv_sec) * 1'000'000'000 + time.tv_nsec;
}

// ioctl, again when a signal interrupted it.
int device_call(int fd, unsigned long request, void* argument)
{
    int result = 0;
    do
    {
        result = ::ioctl(fd, request, argument);
    } while (result == -1 && errno == EINTR);
    return result;
}

std::string error_text()
{
    return std::strerror(errno);
}

// The driver's name for a format, as `v4l2-ctl --list-formats` prints it.
std::string name_of(std::uint32_t fourcc)
{
    std::string name;
    for (int shift = 0; shift < 32; shift += 8)
    {
        const char letter = static_cast<char>((fourcc >> shift) & 0x7f);
        if (letter != ' ')
        {
            name += letter;
        }
    }
    return name;
}

// The formats a device offers, in the driver's order.
std::vector<std::uint32_t> formats_of(int fd)
{
    std::vector<std::uint32_t> formats;
    v4l2_fmtdesc description{};
    description.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    while (device_call(fd, VIDIOC_ENUM_FMT, &description) == 0)
    {
        if (std::find(formats.begin(), formats.end(), description.pixelformat) == formats.end())
        {
            formats.push_back(description.pixelformat);
        }
        ++description.index;
    }
    return formats;
}

// The largest size a device has in a format, by its pixels. Nothing from a driver that lists
// no sizes.
std::optional<std::pair<std::uint32_t, std::uint32_t>> largest_size(int fd, std::uint32_t fourcc)
{
    std::optional<std::pair<std::uint32_t, std::uint32_t>> largest;
    v4l2_frmsizeenum size{};
    size.pixel_format = fourcc;
    for (; device_call(fd, VIDIOC_ENUM_FRAMESIZES, &size) == 0; ++size.index)
    {
        // A driver lists its sizes one by one, or gives the range they are in.
        const bool listed = size.type == V4L2_FRMSIZE_TYPE_DISCRETE;
        const std::uint32_t width = listed ? size.discrete.width : size.stepwise.max_width;
        const std::uint32_t height = listed ? size.discrete.height : size.stepwise.max_height;
        if (!largest || std::uint64_t{ width } * height > std::uint64_t{ largest->first } * largest->second)
        {
            largest = { width, height };
        }
        if (!listed)
        {
            break;
        }
    }
    return largest;
}

// The shortest time between frames a device has for a format and size, which is its highest
// rate. Nothing from a driver that lists no rates.
std::optional<v4l2_fract> shortest_frame_time(int fd, std::uint32_t fourcc, std::uint32_t width, std::uint32_t height)
{
    std::optional<v4l2_fract> shortest;
    v4l2_frmivalenum interval{};
    interval.pixel_format = fourcc;
    interval.width = width;
    interval.height = height;
    for (; device_call(fd, VIDIOC_ENUM_FRAMEINTERVALS, &interval) == 0; ++interval.index)
    {
        const bool listed = interval.type == V4L2_FRMIVAL_TYPE_DISCRETE;
        const v4l2_fract time = listed ? interval.discrete : interval.stepwise.min;
        if (time.denominator != 0 && (!shortest || std::uint64_t{ time.numerator } * shortest->denominator <
                                                       std::uint64_t{ shortest->numerator } * time.denominator))
        {
            shortest = time;
        }
        if (!listed)
        {
            break;
        }
    }
    return shortest;
}

// Opens a video node that captures and streams. Nothing when it is no such device; `reason`
// then says why.
std::optional<UniqueFd> open_capture_device(const std::string& path, std::string& reason)
{
    // Not blocking: a device that went away must not hold the camera's thread in a call.
    UniqueFd fd(::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC));
    if (fd.get() < 0)
    {
        reason = "cannot open " + path + ": " + error_text();
        return std::nullopt;
    }
    v4l2_capability capability{};
    if (device_call(fd.get(), VIDIOC_QUERYCAP, &capability) != 0)
    {
        reason = path + " is not a V4L2 device";
        return std::nullopt;
    }
    // A driver with several nodes says what this one does in device_caps.
    const std::uint32_t does =
        (capability.capabilities & V4L2_CAP_DEVICE_CAPS) != 0 ? capability.device_caps : capability.capabilities;
    if ((does & V4L2_CAP_VIDEO_CAPTURE) == 0 || (does & V4L2_CAP_STREAMING) == 0)
    {
        reason = path + " is not a video capture device that streams";
        return std::nullopt;
    }
    return fd;
}

// The driver's buffers, mapped into the plugin for as long as the camera is open.
class MappedBuffers
{
public:
    MappedBuffers() = default;

    ~MappedBuffers()
    {
        for (const auto& [memory, bytes] : m_buffers)
        {
            ::munmap(memory, bytes);
        }
    }

    MappedBuffers(const MappedBuffers&) = delete;
    MappedBuffers& operator=(const MappedBuffers&) = delete;

    // False when the buffer cannot be mapped; errno says why.
    bool map(int fd, const v4l2_buffer& buffer)
    {
        void* const memory = ::mmap(nullptr, buffer.length, PROT_READ, MAP_SHARED, fd, buffer.m.offset);
        if (memory == MAP_FAILED)
        {
            return false;
        }
        m_buffers.emplace_back(memory, buffer.length);
        return true;
    }

    std::span<const std::byte> at(std::uint32_t index, std::size_t used) const
    {
        const auto& [memory, bytes] = m_buffers.at(index);
        return { static_cast<const std::byte*>(memory), std::min(used, bytes) };
    }

private:
    std::vector<std::pair<void*, std::size_t>> m_buffers;
};

class V4l2Source final : public CameraSource
{
public:
    explicit V4l2Source(const CameraConfig& config)
        : m_logger(isaaccapture::Logger::get("isaaccapture.camera.V4l2Source"))
    {
        // The options are checked before the device is touched, so one the backend does not
        // accept is an error whether or not the camera is there.
        OptionReader options(config);
        const std::string device = options.text("device", DEFAULT_DEVICE);
        std::string format_name = options.text("format", "");
        const std::uint32_t width = options.number("width", 0, 1, 16384);
        const std::uint32_t height = options.number("height", 0, 1, 16384);
        const std::uint32_t fps = options.number("fps", 0, 1, 1000);
        options.finish();

        std::transform(format_name.begin(), format_name.end(), format_name.begin(),
                       [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
        const auto named = std::find_if(
            FORMATS.begin(), FORMATS.end(), [&](const Format& format) { return format.name == format_name; });
        if (!format_name.empty() && named == FORMATS.end())
        {
            options.fail("option 'format' is '" + format_name + "'; it takes grey, yuyv or y8i");
        }
        if ((width == 0) != (height == 0))
        {
            options.fail("options 'width' and 'height' go together; one of them is not set");
        }

        std::string reason;
        std::optional<UniqueFd> fd = open_capture_device(device, reason);
        if (!fd)
        {
            throw CameraNotThere(reason);
        }
        m_fd = std::move(*fd);
        m_format = choose_format(device, named == FORMATS.end() ? nullptr : &*named);
        set_format(device, width, height);
        const double frame_rate = set_frame_rate(device, fps);
        describe_group(config.id, frame_rate);
        start_streaming(device);
    }

    ~V4l2Source() override
    {
        stop();
        int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        device_call(m_fd.get(), VIDIOC_STREAMOFF, &type);
    }

    GroupDescription describe() const override
    {
        return m_group;
    }

    void start(FrameOutput& output) override
    {
        if (m_thread.joinable())
        {
            return;
        }
        m_stopping = false;
        m_thread = std::thread([this, &output] { run(output); });
    }

    void stop() override
    {
        if (!m_thread.joinable())
        {
            return;
        }
        m_stopping = true;
        m_thread.join();
    }

    bool lost() const override
    {
        return m_lost;
    }

private:
    // The format the camera was asked for, or the first of the plugin's that the device has.
    Format choose_format(const std::string& device, const Format* asked) const
    {
        const std::vector<std::uint32_t> offered = formats_of(m_fd.get());
        const auto has = [&](const Format& format)
        { return std::find(offered.begin(), offered.end(), format.fourcc) != offered.end(); };
        if (asked != nullptr && has(*asked))
        {
            return *asked;
        }
        const auto first = std::find_if(FORMATS.begin(), FORMATS.end(), has);
        if (asked == nullptr && first != FORMATS.end())
        {
            return *first;
        }
        std::string names;
        for (const std::uint32_t fourcc : offered)
        {
            names += (names.empty() ? "" : ", ") + name_of(fourcc);
        }
        throw CameraNotThere(
            device + " does not offer " +
            (asked != nullptr ? "format " + std::string(asked->name) : "a format the plugin reads (grey, yuyv, y8i)") +
            "; it offers " + (names.empty() ? "none" : names));
    }

    // Sets the format and the size: the one the camera names, or the largest the device has,
    // so that a camera comes up the same way every time and not as the device was last left.
    // A driver takes the closest size it has; a camera that asked for another is left out,
    // with the size it would get.
    void set_format(const std::string& device, std::uint32_t width, std::uint32_t height)
    {
        v4l2_format format{};
        format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (device_call(m_fd.get(), VIDIOC_G_FMT, &format) != 0)
        {
            throw CameraNotThere(device + " does not say its format: " + error_text());
        }
        format.fmt.pix.pixelformat = m_format.fourcc;
        if (width != 0)
        {
            format.fmt.pix.width = width;
            format.fmt.pix.height = height;
        }
        else if (const auto largest = largest_size(m_fd.get(), m_format.fourcc))
        {
            format.fmt.pix.width = largest->first;
            format.fmt.pix.height = largest->second;
        }
        format.fmt.pix.field = V4L2_FIELD_NONE;
        format.fmt.pix.bytesperline = 0;
        format.fmt.pix.sizeimage = 0;
        if (device_call(m_fd.get(), VIDIOC_S_FMT, &format) != 0)
        {
            throw CameraNotThere(device + " does not take format " + std::string(m_format.name) + ": " + error_text());
        }
        const v4l2_pix_format& set = format.fmt.pix;
        const std::string size = std::to_string(set.width) + "x" + std::to_string(set.height);
        if (set.pixelformat != m_format.fourcc)
        {
            throw CameraNotThere(device + " gives format " + name_of(set.pixelformat) + ", not " +
                                 std::string(m_format.name));
        }
        if (width != 0 && (set.width != width || set.height != height))
        {
            throw CameraNotThere(device + " has no size " + std::to_string(width) + "x" + std::to_string(height) +
                                 " in format " + std::string(m_format.name) + "; the closest is " + size);
        }
        m_width = set.width;
        m_height = set.height;
        m_driver_stride = std::max<std::size_t>(set.bytesperline, row_bytes_of(m_format.content, m_width));
        if (m_width == 0 || m_height == 0)
        {
            throw CameraNotThere(device + " gives an empty image in format " + std::string(m_format.name));
        }
        if (m_format.content == Content::YUYV)
        {
            if (m_width % 2 != 0)
            {
                throw CameraNotThere(device + " gives format yuyv at " + size + ", and a yuyv image has an even width");
            }
            m_color_range = color_range_of(set);
            m_color_matrix = color_matrix_of(set);
        }
    }

    // Asks for a frame rate: the one the camera names, of which a driver takes the closest it
    // has, or the highest the size has. Returns the rate the camera runs at: 0 for a driver
    // that does not say.
    double set_frame_rate(const std::string& device, std::uint32_t fps)
    {
        v4l2_streamparm parameters{};
        parameters.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        const std::optional<v4l2_fract> frame_time =
            fps != 0 ? v4l2_fract{ 1, fps } : shortest_frame_time(m_fd.get(), m_format.fourcc, m_width, m_height);
        std::string refused; // why the driver did not take the rate, when it did not
        if (frame_time)
        {
            parameters.parm.capture.timeperframe = *frame_time;
            if (device_call(m_fd.get(), VIDIOC_S_PARM, &parameters) != 0)
            {
                refused = error_text();
            }
            parameters = {};
            parameters.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        }
        const bool known = device_call(m_fd.get(), VIDIOC_G_PARM, &parameters) == 0 &&
                           parameters.parm.capture.timeperframe.numerator != 0;
        const v4l2_fract& period = parameters.parm.capture.timeperframe;
        // A driver that takes a rate gives the closest it has, and that is the camera's. One
        // that refuses the rate a camera asked for leaves the device as it was: unless that
        // happens to be the rate, the camera is left out rather than run at another.
        if (fps != 0 && !refused.empty() && !(known && std::uint64_t{ period.numerator } * fps == period.denominator))
        {
            throw CameraNotThere(device + " does not take " + std::to_string(fps) + " frames a second: " + refused);
        }
        return known ? static_cast<double>(period.denominator) / period.numerator : 0.0;
    }

    void describe_group(const std::string& id, double frame_rate)
    {
        m_group.id = id;
        const bool pairs = m_format.content == Content::PAIRS;
        const std::uint32_t pixel_bytes = m_format.content == Content::YUYV ? 2 : 1;
        for (std::size_t i = 0; i < (pairs ? 2u : 1u); ++i)
        {
            StreamDescription stream;
            stream.id = id + "/" + (pairs ? (i == 0 ? "left" : "right") : "0");
            stream.pixel_format = m_format.content == Content::YUYV ? PixelFormat::YUYV : PixelFormat::GRAY8;
            stream.width = m_width;
            stream.height = m_height;
            stream.plane_count = 1;
            stream.planes[0] = { 0, m_width * pixel_bytes };
            stream.slot_bytes = std::uint64_t{ m_width } * pixel_bytes * m_height;
            stream.frame_rate = frame_rate;
            stream.color_range = m_color_range;
            stream.color_matrix = m_color_matrix;
            // The driver does not say how the sensor exposes an image, where its lens looks,
            // or which moment of the exposure its time marks.
            m_group.streams.push_back(stream);
        }
    }

    // Has the driver allocate its buffers, maps them, and starts the camera. The camera
    // streams from here on, so what stops it from starting is known while it is opened.
    void start_streaming(const std::string& device)
    {
        v4l2_requestbuffers request{};
        request.count = DRIVER_BUFFERS;
        request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        request.memory = V4L2_MEMORY_MMAP;
        if (device_call(m_fd.get(), VIDIOC_REQBUFS, &request) != 0)
        {
            throw CameraNotThere(device + " gives no buffers: " + error_text());
        }
        if (request.count < 2)
        {
            throw CameraNotThere(device + " gives " + std::to_string(request.count) + " buffer(s); streaming takes two");
        }
        for (std::uint32_t index = 0; index < request.count; ++index)
        {
            v4l2_buffer buffer{};
            buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buffer.memory = V4L2_MEMORY_MMAP;
            buffer.index = index;
            if (device_call(m_fd.get(), VIDIOC_QUERYBUF, &buffer) != 0 || !m_buffers.map(m_fd.get(), buffer) ||
                device_call(m_fd.get(), VIDIOC_QBUF, &buffer) != 0)
            {
                throw CameraNotThere(device + " does not hand over buffer " + std::to_string(index) + ": " + error_text());
            }
        }
        int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (device_call(m_fd.get(), VIDIOC_STREAMON, &type) != 0)
        {
            throw CameraNotThere(device + " does not start: " + error_text());
        }
    }

    // The camera's thread. An error must not leave it, which would end the process: the camera
    // is marked lost, and the plugin closes it and opens it again.
    void run(FrameOutput& output)
    {
        try
        {
            capture(output);
        }
        catch (const std::exception& error)
        {
            m_logger->error("camera '{}' stopped delivering frames: {}", m_group.id, error.what());
            m_lost = true;
        }
    }

    void capture(FrameOutput& output)
    {
        std::vector<ImageInfo> images(m_group.streams.size());
        int silent_ms = 0;
        bool told_of_incomplete = false;
        while (!m_stopping)
        {
            pollfd waiting{ m_fd.get(), POLLIN, 0 };
            const int ready = ::poll(&waiting, 1, WAIT_STEP_MS);
            if (ready < 0 && errno == EINTR)
            {
                continue;
            }
            if (ready == 0)
            {
                silent_ms += WAIT_STEP_MS;
                if (silent_ms >= LOST_AFTER_SILENCE_MS)
                {
                    gone("it delivered no frame for " + std::to_string(LOST_AFTER_SILENCE_MS / 1000) + " s");
                    return;
                }
                continue;
            }
            v4l2_buffer buffer{};
            buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buffer.memory = V4L2_MEMORY_MMAP;
            if (ready < 0 || device_call(m_fd.get(), VIDIOC_DQBUF, &buffer) != 0)
            {
                // Woken for a frame that another wake-up already took: wait again. Anything
                // else is a device that was unplugged or that stopped.
                if (ready > 0 && errno == EAGAIN && (waiting.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0)
                {
                    continue;
                }
                gone(error_text());
                return;
            }
            silent_ms = 0;
            FrameTimeline timeline;
            timeline.sdk_ready_ns = now_ns();
            // The driver's time for the frame. Nearly every driver gives it on the host's
            // monotonic clock, which is then the capture time.
            const std::int64_t device_time_ns =
                static_cast<std::int64_t>(buffer.timestamp.tv_sec) * 1'000'000'000 + buffer.timestamp.tv_usec * 1'000;
            if ((buffer.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC)
            {
                timeline.capture_ns = device_time_ns;
            }
            const std::span<const std::byte> frame = m_buffers.at(buffer.index, buffer.bytesused);
            if (frame.size() < m_driver_stride * (m_height - 1) + row_bytes_of(m_format.content, m_width))
            {
                // Part of an image, as a USB camera delivers when packets were lost: dropped,
                // and its number with it.
                if (!told_of_incomplete)
                {
                    told_of_incomplete = true;
                    m_logger->warn("camera '{}' delivered an incomplete frame; such frames are dropped", m_group.id);
                }
            }
            else if (write(output, frame, images))
            {
                for (ImageInfo& image : images)
                {
                    image.flags = (buffer.flags & V4L2_BUF_FLAG_ERROR) != 0 ?
                                      static_cast<std::uint32_t>(core::camera::IMAGE_FLAG_SDK_WARNING) :
                                      0u;
                    image.device_frame_id = buffer.sequence;
                    image.device_time_ns = device_time_ns;
                }
                output.publish(images, timeline);
            }
            if (device_call(m_fd.get(), VIDIOC_QBUF, &buffer) != 0)
            {
                gone(error_text());
                return;
            }
        }
    }

    // Copies one frame of the driver into free slots: the one copy on the way to a reader.
    // False when a stream has no free slot: the frame is dropped.
    bool write(FrameOutput& output, std::span<const std::byte> frame, std::vector<ImageInfo>& images)
    {
        std::array<std::span<std::byte>, 2> pixels;
        for (std::size_t stream = 0; stream < images.size(); ++stream)
        {
            const std::optional<WritableImage> image = output.acquire(stream);
            if (!image)
            {
                for (std::size_t taken = 0; taken < stream; ++taken)
                {
                    output.abandon(taken, images[taken].slot);
                }
                return false;
            }
            images[stream] = {};
            images[stream].slot = image->slot;
            pixels[stream] = image->data;
        }
        if (m_format.content == Content::PAIRS)
        {
            split_pixel_pairs(frame, m_driver_stride, m_width, m_height, pixels[0], pixels[1]);
            return true;
        }
        // Row by row, which leaves the driver's padding behind.
        const std::size_t row_bytes = row_bytes_of(m_format.content, m_width);
        for (std::uint32_t row = 0; row < m_height; ++row)
        {
            std::memcpy(pixels[0].data() + row * row_bytes, frame.data() + row * m_driver_stride, row_bytes);
        }
        return true;
    }

    // The camera is gone: the plugin lets go of it and opens it again when it is back.
    void gone(const std::string& reason)
    {
        m_logger->warn("camera '{}' stopped delivering frames: {}", m_group.id, reason);
        m_lost = true;
    }

    std::shared_ptr<spdlog::logger> m_logger;
    UniqueFd m_fd;
    MappedBuffers m_buffers;
    Format m_format{};
    std::uint32_t m_width = 0;
    std::uint32_t m_height = 0;
    std::size_t m_driver_stride = 0; // of a row in the driver's buffer
    core::camera::ColorRange m_color_range = core::camera::ColorRange::UNKNOWN;
    core::camera::ColorMatrix m_color_matrix = core::camera::ColorMatrix::UNKNOWN;
    GroupDescription m_group;
    std::thread m_thread;
    std::atomic<bool> m_stopping{ false };
    std::atomic<bool> m_lost{ false };
};

// A name for a video node that stays the same when the kernel numbers its nodes anew: the
// link udev keeps for the port the camera is plugged into and the node's place on the camera.
// The node's own path where there is no such link.
std::string lasting_path_of(const std::string& node)
{
    std::error_code ignored;
    const std::filesystem::path target = std::filesystem::canonical(node, ignored);
    std::vector<std::string> links;
    for (const auto& entry : std::filesystem::directory_iterator("/dev/v4l/by-path", ignored))
    {
        if (!target.empty() && std::filesystem::canonical(entry.path(), ignored) == target)
        {
            links.push_back(entry.path().string());
        }
    }
    return links.empty() ? node : *std::min_element(links.begin(), links.end());
}

// The device of each camera that named none, by the camera's id, from when it was first
// opened: the camera stays that device while the plugin runs.
using ChosenDevices = std::map<std::string, std::string>;

std::vector<OpenedCamera> open(std::span<const CameraConfig> cameras, ChosenDevices& chosen)
{
    // Each camera is a device of its own, so there is nothing to open once for them all.
    std::vector<OpenedCamera> opened;
    for (const CameraConfig& given : cameras)
    {
        // A camera that names no device is the default node when it is first opened. After
        // that it is the device it was, under a name that lasts: a camera that comes back
        // has to be the one that left, and another may have taken the node's number.
        CameraConfig camera = given;
        const bool names_device = camera.options.contains("device");
        const auto kept = chosen.find(camera.id);
        if (!names_device && kept != chosen.end())
        {
            camera.options["device"] = kept->second;
        }
        try
        {
            opened.push_back({ std::make_unique<V4l2Source>(camera), {} });
            if (!names_device && kept == chosen.end())
            {
                chosen[camera.id] = lasting_path_of(DEFAULT_DEVICE);
            }
        }
        catch (const CameraNotThere& absent)
        {
            opened.push_back({ nullptr, absent.what() });
        }
    }
    return opened;
}

// The video nodes that capture in a format the plugin reads, each a camera named after its
// node: /dev/video2 is `v4l2-video2`. The camera's device is the node under a name that
// lasts, so that the camera that comes back after it was unplugged is the one that left.
std::vector<CameraConfig> discover()
{
    std::vector<std::pair<std::uint32_t, std::string>> nodes;
    std::error_code ignored;
    for (const auto& entry : std::filesystem::directory_iterator("/dev", ignored))
    {
        const std::string name = entry.path().filename().string();
        constexpr std::string_view PREFIX = "video";
        std::uint32_t number = 0;
        if (name.starts_with(PREFIX) && name.size() > PREFIX.size() &&
            std::from_chars(name.data() + PREFIX.size(), name.data() + name.size(), number).ptr ==
                name.data() + name.size())
        {
            nodes.emplace_back(number, name);
        }
    }
    std::sort(nodes.begin(), nodes.end());

    std::vector<CameraConfig> found;
    for (const auto& [number, name] : nodes)
    {
        const std::string path = "/dev/" + name;
        std::string reason;
        const std::optional<UniqueFd> fd = open_capture_device(path, reason);
        if (!fd)
        {
            continue;
        }
        const std::vector<std::uint32_t> offered = formats_of(fd->get());
        const bool readable =
            std::any_of(FORMATS.begin(), FORMATS.end(),
                        [&](const Format& format)
                        { return std::find(offered.begin(), offered.end(), format.fourcc) != offered.end(); });
        if (readable)
        {
            found.push_back({ .id = std::string(BACKEND_NAME) + "-" + name,
                              .backend = BACKEND_NAME,
                              .options = { { "device", lasting_path_of(path) } } });
        }
    }
    return found;
}

} // namespace

Backend v4l2_backend()
{
    const auto chosen = std::make_shared<ChosenDevices>();
    return { BACKEND_NAME, "cameras with a Linux video capture driver (V4L2), such as USB cameras",
             [chosen](std::span<const CameraConfig> cameras) { return open(cameras, *chosen); }, discover };
}

// The encoding and the quantization are extended fields of the format: a driver's answer
// carries them only when its `priv` says so. Without them they are the colour space's
// defaults, as they are for a driver that leaves a field at its default.
core::camera::ColorMatrix color_matrix_of(const v4l2_pix_format& format)
{
    if (format.colorspace == V4L2_COLORSPACE_DEFAULT)
    {
        return core::camera::ColorMatrix::UNKNOWN;
    }
    const bool extended = format.priv == V4L2_PIX_FMT_PRIV_MAGIC;
    const std::uint32_t encoding = extended && format.ycbcr_enc != V4L2_YCBCR_ENC_DEFAULT ?
                                       format.ycbcr_enc :
                                       static_cast<std::uint32_t>(V4L2_MAP_YCBCR_ENC_DEFAULT(format.colorspace));
    switch (encoding)
    {
    case V4L2_YCBCR_ENC_601:
    case V4L2_YCBCR_ENC_XV601:
        return core::camera::ColorMatrix::BT601;
    case V4L2_YCBCR_ENC_709:
    case V4L2_YCBCR_ENC_XV709:
        return core::camera::ColorMatrix::BT709;
    case V4L2_YCBCR_ENC_BT2020:
        return core::camera::ColorMatrix::BT2020;
    default:
        return core::camera::ColorMatrix::UNKNOWN;
    }
}

core::camera::ColorRange color_range_of(const v4l2_pix_format& format)
{
    if (format.colorspace == V4L2_COLORSPACE_DEFAULT)
    {
        return core::camera::ColorRange::UNKNOWN;
    }
    const bool extended = format.priv == V4L2_PIX_FMT_PRIV_MAGIC;
    const std::uint32_t range =
        extended && format.quantization != V4L2_QUANTIZATION_DEFAULT ?
            format.quantization :
            static_cast<std::uint32_t>(V4L2_MAP_QUANTIZATION_DEFAULT(
                false, format.colorspace, extended ? format.ycbcr_enc : std::uint32_t{ V4L2_YCBCR_ENC_DEFAULT }));
    return range == V4L2_QUANTIZATION_FULL_RANGE ? core::camera::ColorRange::FULL : core::camera::ColorRange::LIMITED;
}

void split_pixel_pairs(std::span<const std::byte> pairs,
                       std::size_t pair_stride,
                       std::uint32_t width,
                       std::uint32_t height,
                       std::span<std::byte> left,
                       std::span<std::byte> right)
{
    const std::size_t pixels = std::size_t{ width } * height;
    if (height == 0 || pair_stride < std::size_t{ width } * 2 ||
        pairs.size() < pair_stride * (height - 1) + std::size_t{ width } * 2 || left.size() < pixels ||
        right.size() < pixels)
    {
        throw std::invalid_argument("an image of pixel pairs is smaller than its size says, or a half has no room");
    }
    for (std::uint32_t row = 0; row < height; ++row)
    {
        const std::byte* pair = pairs.data() + row * pair_stride;
        std::byte* const to_left = left.data() + std::size_t{ row } * width;
        std::byte* const to_right = right.data() + std::size_t{ row } * width;
        for (std::uint32_t x = 0; x < width; ++x, pair += 2)
        {
            to_left[x] = pair[0];
            to_right[x] = pair[1];
        }
    }
}

} // namespace plugins::camera_v4l2
