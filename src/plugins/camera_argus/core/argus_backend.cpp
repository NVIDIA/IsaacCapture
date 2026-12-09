// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_argus/argus_backend.hpp"

#include <Argus/Argus.h>
#include <Argus/Ext/InternalFrameCount.h>
#include <Argus/Ext/SensorTimestampTsc.h>
#include <EGL/egl.h>
#include <camera/dmabuf_pool.hpp>
#include <camera/options.hpp>
#include <camera/pair_matcher.hpp>
#include <log_bridge/logger.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <nvbufsurface.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace plugins::camera_argus
{

using core::camera::Backend;
using core::camera::CameraConfig;
using core::camera::CameraSource;
using core::camera::CaptureMoment;
using core::camera::ColorRange;
using core::camera::DmabufLayout;
using core::camera::FrameOutput;
using core::camera::FrameTimeline;
using core::camera::GroupDescription;
using core::camera::ImageInfo;
using core::camera::OpenedCamera;
using core::camera::OptionReader;
using core::camera::PairMatcher;
using core::camera::PixelFormat;
using core::camera::StreamDescription;
using core::camera::TIME_UNKNOWN;

namespace
{

constexpr const char* BACKEND_NAME = "argus";

// The buffers Argus needs in hand to keep capturing, on top of what readers hold: with two
// it stalls.
constexpr std::uint32_t ARGUS_RESERVE = 4;

// How long one wait for an image is, so that a stop is noticed.
constexpr std::uint64_t ACQUIRE_TIMEOUT_NS = 100'000'000;

// A camera that delivers no new image for this long is gone, or for this many frames where
// that is longer. The first image takes longer: a board that has just started takes seconds
// to bring a sensor up.
constexpr std::chrono::seconds FIRST_IMAGE(10);
constexpr std::chrono::seconds SILENCE(1);
constexpr std::uint64_t SILENT_FRAMES = 4;

// How long Argus is given to finish the captures it has begun when a camera stops.
constexpr std::uint64_t IDLE_TIMEOUT_NS = 2'000'000'000;

constexpr std::chrono::seconds UNPAIRED_LOG_INTERVAL(10);

// The images the delivered rate is measured between: not the first ones, which come as the
// sensor settles.
constexpr int RATE_CHECK_FIRST = 10;
constexpr int RATE_CHECK_LAST = 70;

// A capture time further back than this is not one: the counter it was read from is then
// not the clock it is taken for.
constexpr std::int64_t OLDEST_CAPTURE_NS = 1'000'000'000;

std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Who else can have the cameras, for the reason a camera is not there: Argus runs inside the
// plugin and owns them, unless the plugin is built as a client of the board's daemon.
#ifdef CAMERA_ARGUS_USE_DAEMON
constexpr const char* ARGUS_NOT_THERE = "is nvargus-daemon running?";
constexpr const char* SENSOR_TAKEN = "is it connected, and free?";
#else
constexpr const char* ARGUS_NOT_THERE =
    "Argus runs inside this plugin and owns the cameras: is nvargus-daemon stopped, and no other camera program running?";
constexpr const char* SENSOR_TAKEN =
    "is it connected, and free? Argus runs inside this plugin: nvargus-daemon and other camera programs have to be stopped";
#endif

// The camera is not there to be opened; the plugin looks for it again.
class CameraNotThere : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

// The board's counter in nanoseconds, which is the clock Argus stamps a sensor's start of
// frame with; 0 where it cannot be read.
std::uint64_t board_counter_ns()
{
#if defined(__aarch64__)
    std::uint64_t ticks = 0;
    std::uint64_t hz = 0;
    asm volatile("isb; mrs %0, cntvct_el0" : "=r"(ticks));
    asm volatile("mrs %0, cntfrq_el0" : "=r"(hz));
    return hz == 0 ? 0 : (ticks / hz) * 1'000'000'000ull + (ticks % hz) * 1'000'000'000ull / hz;
#else
    return 0;
#endif
}

// A reading of the two clocks that took longer than this was interrupted between them, and
// its middle is not where the counter was read.
constexpr std::int64_t NARROW_READING_NS = 50'000;

// How long a reading stands for the ones after it that were interrupted.
constexpr std::int64_t READING_STANDS_NS = 1'000'000'000;

// Places a time on the board's counter on the host's monotonic clock. The two are read
// together, and only a reading that was not interrupted counts: the narrowest of a few.
// Where none is narrow enough the last one that was stands, for a second: the two clocks
// drift apart by half a millisecond a second at the very most, and a time that may be
// further out than that is not given.
class HostClock
{
public:
    // Nothing while the two clocks have not been placed against each other in the last second.
    std::optional<std::int64_t> time_of(std::uint64_t counter_ns)
    {
        std::int64_t narrowest = NARROW_READING_NS;
        std::int64_t now = 0;
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            const std::int64_t before = now_ns();
            const std::uint64_t counter = board_counter_ns();
            now = now_ns();
            if (counter != 0 && now - before < narrowest)
            {
                narrowest = now - before;
                m_offset = before + (now - before) / 2 - static_cast<std::int64_t>(counter);
                m_offset_at = now;
            }
        }
        if (!m_offset || now - m_offset_at > READING_STANDS_NS)
        {
            return std::nullopt;
        }
        return static_cast<std::int64_t>(counter_ns) + *m_offset;
    }

private:
    std::optional<std::int64_t> m_offset; // the host's clock less the counter, at the last narrow reading
    std::int64_t m_offset_at = 0; // when that reading was, on the host's clock
};

// What Argus has open for the process: the provider and the sensors it lists. The cameras of
// the plugin share it.
class ArgusSystem
{
public:
    // Argus is given its buffers on the display the camera library shares them on.
    ArgusSystem() : m_display(static_cast<EGLDisplay>(core::camera::dmabuf_display()))
    {
        Argus::Status status = Argus::STATUS_OK;
        m_provider.reset(Argus::CameraProvider::create(&status));
        m_interface = Argus::interface_cast<Argus::ICameraProvider>(m_provider);
        if (m_interface == nullptr || m_interface->getCameraDevices(&m_devices) != Argus::STATUS_OK)
        {
            throw CameraNotThere("Argus cannot be started (status " + std::to_string(status) + "): " + ARGUS_NOT_THERE);
        }
    }

    Argus::ICameraProvider& provider() const
    {
        return *m_interface;
    }

    EGLDisplay display() const
    {
        return m_display;
    }

    Argus::CameraDevice* device(std::uint32_t index) const
    {
        if (index >= m_devices.size())
        {
            throw CameraNotThere("Argus has no camera device " + std::to_string(index) + "; it lists " +
                                 std::to_string(m_devices.size()));
        }
        return m_devices[index];
    }


private:
    EGLDisplay m_display;
    Argus::UniqueObj<Argus::CameraProvider> m_provider;
    Argus::ICameraProvider* m_interface = nullptr;
    std::vector<Argus::CameraDevice*> m_devices;
};

// The frame duration a camera holds: that of the rate asked for, else the fastest the mode
// has. A rate is a whole number and a duration a whole number of nanoseconds, so a mode's own
// rate can be a nanosecond outside what the mode says it takes.
std::uint64_t frame_duration_of(const Argus::Range<std::uint64_t>& durations,
                                std::uint32_t fps,
                                std::uint32_t device,
                                std::uint32_t mode)
{
    if (durations.min() == 0)
    {
        throw CameraNotThere("sensor " + std::to_string(device) + " does not say how fast its mode " +
                             std::to_string(mode) + " is");
    }
    if (fps == 0)
    {
        return durations.min();
    }
    const std::uint64_t asked_ns = 1'000'000'000ull / fps;
    if (asked_ns + 1 < durations.min() || asked_ns > durations.max() + 1)
    {
        throw CameraNotThere("mode " + std::to_string(mode) + " of sensor " + std::to_string(device) +
                             " does not capture " + std::to_string(fps) + " images per second");
    }
    return std::clamp(asked_ns, durations.min(), durations.max());
}

// One image as Argus handed it over.
struct Captured
{
    Argus::Buffer* buffer = nullptr; // null for none
    std::uint32_t slot = 0;
    std::uint64_t capture_id = 0;
    std::uint64_t start_of_frame_ns = 0; // on the board's counter; 0 when Argus did not say
    std::int64_t ready_ns = 0; // when Argus handed it over, on the host's clock
};

// One sensor of a camera, with what Argus has open for it while the camera captures.
struct Eye
{
    std::uint32_t device_index = 0;
    Argus::CameraDevice* device = nullptr;
    Argus::SensorMode* mode = nullptr;
    // The sensor's session, for as long as the camera is open.
    Argus::UniqueObj<Argus::CaptureSession> session;
    Argus::ICaptureSession* i_session = nullptr;

    // What a capture needs, between start and stop.
    Argus::UniqueObj<Argus::OutputStream> stream;
    Argus::IBufferOutputStream* i_stream = nullptr;
    Argus::UniqueObj<Argus::Request> request;
    // Per slot: the pool's buffer as Argus has it, and its surface while it is an EGL image.
    std::vector<Argus::UniqueObj<Argus::Buffer>> buffers;
    std::vector<NvBufSurface*> surfaces;
    std::thread thread;
    bool controls_reported = false;
};

void must(Argus::Status status, const char* what)
{
    if (status != Argus::STATUS_OK)
    {
        throw std::runtime_error(std::string("Argus: ") + what + " failed (status " + std::to_string(status) + ")");
    }
}

template <typename Interface, typename Object>
Interface& interface_of(Object* object, const char* what)
{
    Interface* const interface = Argus::interface_cast<Interface>(object);
    if (interface == nullptr)
    {
        throw std::runtime_error(std::string("Argus: ") + what + " failed");
    }
    return *interface;
}

// A camera as its options name it.
struct Wanted
{
    std::vector<std::uint32_t> devices; // one sensor, or the left and the right one of a pair
    std::uint32_t mode = 0;
    std::uint32_t fps = 0; // 0 for the fastest the mode has
    DmabufLayout layout = DmabufLayout::ROWS;
    std::optional<std::uint64_t> exposure_ns;
    std::optional<float> analog_gain;
    std::optional<float> digital_gain;
};

/**
 * @brief What a camera's options ask for. Argus is not needed for it, so an option the
 * backend does not accept is refused whether the board's cameras are there or not.
 * @throws std::invalid_argument for an option the backend does not accept.
 */
Wanted read_options(const CameraConfig& config)
{
    OptionReader options(config);
    Wanted wanted;
    if (config.options.contains("left") || config.options.contains("right"))
    {
        if (config.options.contains("device") || !config.options.contains("left") || !config.options.contains("right"))
        {
            options.fail("a pair of sensors is named with 'left' and 'right', one sensor with 'device'");
        }
        wanted.devices = { options.number("left", 0, 0, 63), options.number("right", 1, 0, 63) };
        if (wanted.devices[0] == wanted.devices[1])
        {
            options.fail("'left' and 'right' name the same sensor");
        }
    }
    else
    {
        wanted.devices = { options.number("device", 0, 0, 63) };
    }
    wanted.mode = options.number("mode", 0, 0, 63);
    wanted.fps = options.number("fps", 0, 0, 240);
    const std::string layout = options.text("layout", "rows");
    if (config.options.contains("exposure_us"))
        wanted.exposure_ns = std::uint64_t(options.number("exposure_us", 0, 1, UINT32_MAX)) * 1000;
    const auto gain = [&](const char* key) -> std::optional<float>
    {
        if (!config.options.contains(key))
            return std::nullopt;
        const std::string value = options.text(key, "");
        float parsed = 0;
        const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || !std::isfinite(parsed) || parsed <= 0)
            options.fail(std::string("option '") + key + "' must be a finite positive gain multiplier");
        return parsed;
    };
    wanted.analog_gain = gain("analog_gain");
    wanted.digital_gain = gain("digital_gain");

    options.finish();
    if (layout != "rows" && layout != "blocks")
    {
        options.fail("option 'layout' is '" + layout + "'; it takes rows or blocks");
    }
    wanted.layout = layout == "blocks" ? DmabufLayout::BLOCKS : DmabufLayout::ROWS;
    return wanted;
}

class ArgusSource final : public CameraSource
{
public:
    /**
     * @throws CameraNotThere if a sensor or its mode is not there, or the sensor is taken.
     */
    ArgusSource(const std::string& id, const Wanted& wanted, std::shared_ptr<ArgusSystem> system)
        : m_id(id),
          m_system(std::move(system)),
          m_controls(wanted),
          m_logger(isaaccapture::Logger::get("isaaccapture.camera.ArgusSource"))
    {
        const std::vector<std::uint32_t>& devices = wanted.devices;
        const bool pair = devices.size() == 2;
        const std::uint32_t mode_index = wanted.mode;
        const std::uint32_t fps = wanted.fps;

        m_group.id = id;
        for (std::size_t i = 0; i < devices.size(); ++i)
        {
            auto eye = std::make_unique<Eye>();
            eye->device_index = devices[i];
            eye->device = m_system->device(devices[i]);
            std::vector<Argus::SensorMode*> modes;
            auto& properties = interface_of<Argus::ICameraProperties>(eye->device, "asking a sensor for its properties");
            must(properties.getAllSensorModes(&modes), "listing a sensor's modes");
            if (mode_index >= modes.size())
            {
                throw CameraNotThere("sensor " + std::to_string(devices[i]) + " has no mode " +
                                     std::to_string(mode_index) + "; it has " + std::to_string(modes.size()));
            }
            eye->mode = modes[mode_index];
            auto& mode = interface_of<Argus::ISensorMode>(eye->mode, "asking a sensor for a mode");
            const std::uint64_t duration_ns =
                frame_duration_of(mode.getFrameDurationRange(), fps, devices[i], mode_index);
            const auto require_range = [&](const auto& value, const auto& range, const char* name)
            {
                if (value && (*value < range.min() || *value > range.max()))
                    throw CameraNotThere(std::string(name) + " is outside sensor " + std::to_string(devices[i]) +
                                         " mode " + std::to_string(mode_index) + " range [" +
                                         std::to_string(range.min()) + ", " + std::to_string(range.max()) + "]");
            };
            require_range(wanted.exposure_ns, mode.getExposureTimeRange(), "exposure (ns)");
            require_range(wanted.analog_gain, mode.getAnalogGainRange(), "analog_gain");
            require_range(wanted.digital_gain, properties.getIspDigitalGainRange(), "digital_gain");
            if (wanted.exposure_ns && *wanted.exposure_ns > duration_ns)
                throw CameraNotThere("exposure_us exceeds the requested frame duration");
            if (i == 0)
            {
                m_frame_duration_ns = duration_ns;
            }
            else if (duration_ns != m_frame_duration_ns)
            {
                throw CameraNotThere("the sensors of the pair do not capture at the same rate in mode " +
                                     std::to_string(mode_index));
            }

            // The sensor is taken here, for as long as the camera is open: one that another
            // process has, or that does not answer, is a camera that is not there, which the
            // plugin waits for. Each sensor has a session of its own, also in a pair.
            Argus::Status status = Argus::STATUS_OK;
            eye->session.reset(m_system->provider().createCaptureSession(eye->device, &status));
            eye->i_session = Argus::interface_cast<Argus::ICaptureSession>(eye->session);
            if (eye->i_session == nullptr)
            {
                throw CameraNotThere("sensor " + std::to_string(devices[i]) + " cannot be opened (status " +
                                     std::to_string(status) + "): " + SENSOR_TAKEN);
            }

            StreamDescription stream;
            stream.id = id + "/" + (pair ? (i == 0 ? "left" : "right") : "0");
            stream.pixel_format = PixelFormat::NV12;
            stream.width = mode.getResolution().width();
            stream.height = mode.getResolution().height();
            stream.dmabuf_layout = wanted.layout;
            stream.frame_rate = 1e9 / static_cast<double>(duration_ns);
            // Argus stamps the start of frame, which is when the first row leaves the sensor:
            // the end of that row's exposure.
            stream.capture_moment = CaptureMoment::EXPOSURE_END;
            // Argus writes luma over the whole of 0 to 255, as measured on an AGX Orin, though
            // the board calls the buffer it writes into limited range. It does not say which
            // matrix its chroma is in, so none is stated.
            stream.color_range = ColorRange::FULL;
            core::camera::describe_dmabuf_stream(stream);
            m_group.streams.push_back(stream);
            m_eyes.push_back(std::move(eye));
        }
    }

    ~ArgusSource() override
    {
        stop();
    }

    GroupDescription describe() const override
    {
        return m_group;
    }

    std::uint32_t backend_reserve() const override
    {
        return ARGUS_RESERVE;
    }

    void start(FrameOutput& output) override
    {
        if (m_capturing)
        {
            return;
        }
        m_stopping = false;
        m_pairs = PairMatcher<Captured>(m_frame_duration_ns / 2);
        m_offset_logged = false;
        m_frame_sets = 0;
        m_published_ns = now_ns();
        m_prepared = true;
        for (std::size_t i = 0; i < m_eyes.size(); ++i)
        {
            prepare(*m_eyes[i], i, output);
        }
        // From here Argus is given each buffer nobody else has: all that are free now, and
        // each one again when its readers have given it back.
        {
            const std::lock_guard<std::mutex> lock(m_buffers_mutex);
            m_capturing = true;
        }
        output.on_slot_free([this](std::size_t stream, std::uint32_t slot) { give_to_argus(stream, slot); });
        m_rate_images = 0;
        for (std::size_t i = 0; i < m_eyes.size(); ++i)
        {
            m_eyes[i]->thread = std::thread([this, i, &output] { capture(i, output); });
        }
        for (const std::unique_ptr<Eye>& eye : m_eyes)
        {
            must(eye->i_session->repeat(eye->request.get()), "starting the capture");
        }
    }

    bool lost() const override
    {
        return m_lost;
    }

    void stop() override
    {
        // A camera that was stopped has nothing left to stop, and waiting for a sensor that
        // is gone to finish takes seconds.
        if (!m_prepared)
        {
            return;
        }
        m_stopping = true;
        for (const std::unique_ptr<Eye>& eye : m_eyes)
        {
            eye->i_session->stopRepeat();
        }
        for (const std::unique_ptr<Eye>& eye : m_eyes)
        {
            if (eye->thread.joinable())
            {
                eye->thread.join();
            }
        }
        // A reader that gives a frame set back from here on finds no Argus to hand its buffer to.
        {
            const std::lock_guard<std::mutex> lock(m_buffers_mutex);
            m_capturing = false;
        }
        for (const std::unique_ptr<Eye>& eye : m_eyes)
        {
            close(*eye);
        }
        m_prepared = false;
    }

private:
    // Makes what a capture needs on a sensor's session: a stream of buffers, with the pool's
    // buffers as the ones Argus writes into, and the request that is repeated.
    void prepare(Eye& eye, std::size_t stream, FrameOutput& output)
    {
        Argus::Status status = Argus::STATUS_OK;
        Argus::UniqueObj<Argus::OutputStreamSettings> settings(
            eye.i_session->createOutputStreamSettings(Argus::STREAM_TYPE_BUFFER));
        must(interface_of<Argus::IOutputStreamSettings>(settings.get(), "making a stream's settings")
                 .setCameraDevice(eye.device),
             "choosing a stream's sensor");
        auto& buffer_stream = interface_of<Argus::IBufferOutputStreamSettings>(settings.get(), "making a buffer stream");
        must(buffer_stream.setBufferType(Argus::BUFFER_TYPE_EGL_IMAGE), "choosing the kind of buffer");
        buffer_stream.setMetadataEnable(true);
        eye.stream.reset(eye.i_session->createOutputStream(settings.get(), &status));
        eye.i_stream = Argus::interface_cast<Argus::IBufferOutputStream>(eye.stream);
        if (eye.i_stream == nullptr)
        {
            must(status == Argus::STATUS_OK ? Argus::STATUS_UNAVAILABLE : status, "making a stream of buffers");
        }

        // Each slot's buffer becomes an EGL image, and Argus a buffer of its own for it. A
        // new one is the camera's until it is handed to Argus.
        Argus::UniqueObj<Argus::BufferSettings> buffer_settings(eye.i_stream->createBufferSettings(&status));
        auto& image_settings = interface_of<Argus::IEGLImageBufferSettings>(buffer_settings.get(), "making a buffer");
        must(image_settings.setEGLDisplay(m_system->display()), "naming the EGL display");
        const std::uint32_t slot_count = output.slot_count(stream);
        eye.buffers.resize(slot_count);
        for (std::uint32_t slot = 0; slot < slot_count; ++slot)
        {
            NvBufSurface* surface = nullptr;
            if (NvBufSurfaceFromFd(output.slot_dmabuf(stream, slot), reinterpret_cast<void**>(&surface)) != 0 ||
                surface == nullptr || NvBufSurfaceMapEglImage(surface, 0) != 0)
            {
                throw std::runtime_error("the board gives no EGL image of a slot's buffer");
            }
            eye.surfaces.push_back(surface);
            must(image_settings.setEGLImage(surface->surfaceList[0].mappedAddr.eglImage), "naming a buffer's image");
            eye.buffers[slot].reset(eye.i_stream->createBuffer(buffer_settings.get(), &status));
            if (!eye.buffers[slot])
            {
                must(status == Argus::STATUS_OK ? Argus::STATUS_UNAVAILABLE : status, "making a buffer");
            }
        }

        eye.request.reset(eye.i_session->createRequest(Argus::CAPTURE_INTENT_PREVIEW, &status));
        auto& request = interface_of<Argus::IRequest>(eye.request.get(), "making a request");
        must(request.enableOutputStream(eye.stream.get()), "choosing the request's stream");
        auto& source =
            interface_of<Argus::ISourceSettings>(request.getSourceSettings(), "asking for the sensor's settings");
        must(source.setSensorMode(eye.mode), "choosing the sensor's mode");
        if (m_controls.exposure_ns)
            must(source.setExposureTimeRange(Argus::Range<std::uint64_t>(*m_controls.exposure_ns)), "fixing exposure");
        if (m_controls.analog_gain)
            must(source.setGainRange(Argus::Range<float>(*m_controls.analog_gain)), "fixing analog gain");
        if (m_controls.digital_gain)
            must(interface_of<Argus::IAutoControlSettings>(request.getAutoControlSettings(), "asking for auto controls")
                     .setIspDigitalGainRange(Argus::Range<float>(*m_controls.digital_gain)),
                 "fixing digital gain");

        // The frame rate is held: left free, the exposure stretches the frame in dim light,
        // and a camera that is triggered with others then no longer fits them.
        must(source.setFrameDurationRange(Argus::Range<std::uint64_t>(m_frame_duration_ns, m_frame_duration_ns)),
             "holding the frame rate");
        must(interface_of<Argus::IAutoControlSettings>(
                 request.getAutoControlSettings(), "asking for the exposure's settings")
                 .setAeAntibandingMode(Argus::AE_ANTIBANDING_MODE_OFF),
             "turning antibanding off");
    }

    // Lets go of what a capture needed. The sensor's session stays the camera's, and the
    // pool's buffers stay.
    void close(Eye& eye)
    {
        eye.i_session->waitForIdle(IDLE_TIMEOUT_NS);
        eye.request.reset();
        eye.controls_reported = false;
        eye.buffers.clear();
        for (NvBufSurface* surface : eye.surfaces)
        {
            NvBufSurfaceUnMapEglImage(surface, 0);
        }
        eye.surfaces.clear();
        eye.stream.reset();
        eye.i_stream = nullptr;
    }

    // Hands a slot's buffer to Argus to capture into. Called by the library for each slot
    // that nobody holds, on whichever thread let go of it.
    // Hands a buffer to Argus to capture into. One that Argus does not take is with nobody
    // from then on, so it is counted and said.
    void give_back(Eye& eye, Argus::Buffer* buffer)
    {
        if (eye.i_stream->releaseBuffer(buffer) != Argus::STATUS_OK)
        {
            ++m_refused;
        }
    }

    void give_to_argus(std::size_t stream, std::uint32_t slot)
    {
        const std::lock_guard<std::mutex> lock(m_buffers_mutex);
        if (m_capturing)
        {
            give_back(*m_eyes[stream], m_eyes[stream]->buffers[slot].get());
        }
    }

    // One sensor's thread: takes each image Argus has filled and passes it on.
    void capture(std::size_t stream, FrameOutput& output)
    {
        Eye& eye = *m_eyes[stream];
        try
        {
            auto delivered = std::chrono::steady_clock::now();
            auto unpaired_logged = delivered;
            const std::chrono::nanoseconds silence = std::max<std::chrono::nanoseconds>(
                SILENCE, std::chrono::nanoseconds(SILENT_FRAMES * m_frame_duration_ns));
            std::chrono::nanoseconds patience = std::max<std::chrono::nanoseconds>(FIRST_IMAGE, silence);
            std::optional<std::uint64_t> previous;
            while (!m_stopping)
            {
                Argus::Status status = Argus::STATUS_OK;
                Argus::Buffer* const buffer = eye.i_stream->acquireBuffer(ACQUIRE_TIMEOUT_NS, &status);
                const std::int64_t ready_ns = now_ns();
                if (buffer == nullptr && status != Argus::STATUS_TIMEOUT)
                {
                    if (m_stopping)
                    {
                        break; // the stream ends when its capture is stopped
                    }
                    throw std::runtime_error("Argus hands over no image (status " + std::to_string(status) + ")");
                }
                // What counts is a new image: Argus can hand over the same capture again.
                const std::optional<Captured> image = buffer != nullptr ? read(eye, buffer, ready_ns) : std::nullopt;
                if (image && image->capture_id != previous)
                {
                    previous = image->capture_id;
                    delivered = std::chrono::steady_clock::now();
                    patience = silence;
                    deliver(stream, *image, output);
                    // After the image is on its way: the check logs, once.
                    if (stream == 0)
                    {
                        check_rate(*image);
                    }
                }
                else
                {
                    if (buffer != nullptr)
                    {
                        give_back(eye, buffer);
                    }
                    if (std::chrono::steady_clock::now() - delivered > patience)
                    {
                        throw std::runtime_error(
                            "sensor " + std::to_string(eye.device_index) + " delivered no image for " +
                            std::to_string(std::chrono::duration_cast<std::chrono::seconds>(patience).count()) +
                            " seconds");
                    }
                }
                // Both sensors of a pair can deliver while no two of their images are of one
                // moment: then no frame set goes out, which is a camera that is gone too.
                if (m_eyes.size() == 2)
                {
                    const std::chrono::nanoseconds wait =
                        m_frame_sets == 0 ? std::max<std::chrono::nanoseconds>(FIRST_IMAGE, silence) : silence;
                    if (now_ns() - m_published_ns > wait.count())
                    {
                        throw std::runtime_error(
                            "its two sensors' images made no pair for " +
                            std::to_string(std::chrono::duration_cast<std::chrono::seconds>(wait).count()) + " seconds");
                    }
                }
                if (stream == 0 && std::chrono::steady_clock::now() - unpaired_logged > UNPAIRED_LOG_INTERVAL)
                {
                    unpaired_logged = std::chrono::steady_clock::now();
                    if (const std::uint64_t unpaired = m_unpaired.exchange(0); unpaired != 0)
                    {
                        m_logger->warn("camera '{}': {} image(s) had no partner from the other sensor and were dropped",
                                       m_id, unpaired);
                    }
                    if (const std::uint64_t unreadable = m_unreadable.exchange(0); unreadable != 0)
                    {
                        m_logger->warn(
                            "camera '{}': Argus said nothing of {} image(s), as after a capture error, "
                            "and they were dropped",
                            m_id, unreadable);
                    }
                    if (const std::uint64_t refused = m_refused.exchange(0); refused != 0)
                    {
                        m_logger->warn("camera '{}': Argus did not take back {} buffer(s), and captures without them",
                                       m_id, refused);
                    }
                    if (const std::uint64_t untimed = m_untimed.exchange(0); untimed != 0)
                    {
                        m_logger->warn(
                            "camera '{}': {} frame set(s) went out without a capture time: the board's "
                            "counter could not be placed on the host's clock",
                            m_id, untimed);
                    }
                }
            }
        }
        catch (const std::exception& error)
        {
            // The camera is reported lost, and the plugin opens it again when it is back.
            m_logger->error("camera '{}' stopped delivering: {}", m_id, error.what());
            m_lost = true;
            m_stopping = true;
        }
    }

    // Compares the rate the camera captures at with the one it is described with, once, over
    // a couple of seconds after its first images. Readers are told the described rate, and a
    // sensor that is triggered from outside keeps the trigger's rate whatever it is asked for.
    // Captures are counted by their numbers: an image that did not arrive was still captured.
    void check_rate(const Captured& image)
    {
        if (image.start_of_frame_ns == 0 || m_rate_images > RATE_CHECK_LAST)
        {
            return;
        }
        if (m_rate_images == RATE_CHECK_FIRST)
        {
            m_rate_from_ns = image.start_of_frame_ns;
            m_rate_from_capture = image.capture_id;
        }
        else if (m_rate_images == RATE_CHECK_LAST && image.start_of_frame_ns > m_rate_from_ns)
        {
            const double described = m_group.streams[0].frame_rate;
            const double captured = static_cast<double>(image.capture_id - m_rate_from_capture) * 1e9 /
                                    static_cast<double>(image.start_of_frame_ns - m_rate_from_ns);
            if (std::abs(captured - described) > 0.02 * described)
            {
                m_logger->warn(
                    "camera '{}' captures {:.2f} images per second and is described with {:.2f}: a "
                    "sensor that is triggered from outside keeps its trigger's rate, which the option "
                    "'fps' is for",
                    m_id, captured, described);
            }
        }
        ++m_rate_images;
    }

    // What Argus says of an image it hands over. Nothing for an image it says nothing of, as
    // after a capture error: that one cannot be placed among the others and is dropped, and
    // the gap in the captures' numbers says so to readers.
    std::optional<Captured> read(Eye& eye, Argus::Buffer* buffer, std::int64_t ready_ns)
    {
        // Every question to Argus is a call to its daemon, so only what a frame set needs is
        // asked: the capture's number and its start of frame. The slot is known here.
        std::uint32_t slot = 0;
        while (slot < eye.buffers.size() && eye.buffers[slot].get() != buffer)
        {
            ++slot;
        }
        const Argus::IBuffer* const i_buffer = Argus::interface_cast<Argus::IBuffer>(buffer);
        const Argus::CaptureMetadata* const metadata = i_buffer != nullptr ? i_buffer->getMetadata() : nullptr;
        const auto* const i_metadata = Argus::interface_cast<const Argus::ICaptureMetadata>(metadata);
        if (slot == eye.buffers.size())
        {
            throw std::runtime_error("Argus handed over a buffer that is not one of the camera's");
        }
        if (i_metadata == nullptr)
        {
            ++m_unreadable;
            return std::nullopt;
        }
        // Argus's count of the sensor's captures, its own included, where it gives one: a frame
        // it drops for lack of a buffer leaves a gap there, and none in the requests' numbers.
        const auto* const i_count = Argus::interface_cast<const Argus::Ext::IInternalFrameCount>(metadata);
        Captured image{ buffer, slot, i_count != nullptr ? i_count->getInternalFrameCount() : i_metadata->getCaptureId(),
                        0, ready_ns };
        if (const auto* const i_tsc = Argus::interface_cast<const Argus::Ext::ISensorTimestampTsc>(metadata))
        {
            image.start_of_frame_ns = i_tsc->getSensorSofTimestampTsc();
        }
        // One metadata read per sensor/start verifies applied values without per-frame RPCs.
        if (!eye.controls_reported && (m_controls.exposure_ns || m_controls.analog_gain || m_controls.digital_gain))
        {
            m_logger->info("camera '{}' sensor {} first capture controls: exposure_us={} analog_gain={} digital_gain={}",
                           m_id, eye.device_index, i_metadata->getSensorExposureTime() / 1000.0,
                           i_metadata->getSensorAnalogGain(), i_metadata->getIspDigitalGain());
            eye.controls_reported = true;
        }
        return image;
    }

    // Passes an image on: published at once for a single sensor, and for a pair when both
    // images of one moment are there. The buffer of an image that finds no partner goes
    // straight back to Argus.
    void deliver(std::size_t stream, const Captured& image, FrameOutput& output)
    {
        if (m_eyes.size() == 1)
        {
            publish({ &image, 1 }, output);
            return;
        }
        if (image.start_of_frame_ns == 0)
        {
            throw std::runtime_error("Argus does not say when sensor " + std::to_string(m_eyes[stream]->device_index) +
                                     " began its frame, and a pair is put together by that");
        }
        PairMatcher<Captured>::Result result;
        {
            // Sensors that are triggered together begin their frames together: images less
            // than half a frame apart are of one moment. Published under the lock, so that
            // the frame sets of the two threads go out in order.
            const std::lock_guard<std::mutex> lock(m_pair_mutex);
            result = m_pairs.add(stream, image, image.start_of_frame_ns);
            if (result.pair)
            {
                publish(*result.pair, output);
                if (!std::exchange(m_offset_logged, true))
                {
                    m_logger->info("camera '{}': sensor {} begins its frames {:+.3f} ms from sensor {}", m_id,
                                   m_eyes[1]->device_index, static_cast<double>(result.apart_ns) / 1e6,
                                   m_eyes[0]->device_index);
                }
            }
        }
        // Outside the lock: handing a buffer back is a call into Argus.
        for (std::size_t eye = 0; eye < result.dropped.size(); ++eye)
        {
            if (result.dropped[eye])
            {
                ++m_unpaired;
                give_back(*m_eyes[eye], result.dropped[eye]->buffer);
            }
        }
    }

    // Publishes one frame set: images[i] is stream i's. Argus has finished an image when it
    // hands it over, so readers may look at it from here.
    void publish(std::span<const Captured> set, FrameOutput& output)
    {
        std::array<ImageInfo, 2> images = {};
        FrameTimeline timeline;
        for (std::size_t stream = 0; stream < set.size(); ++stream)
        {
            output.claim(stream, set[stream].slot);
            images[stream].slot = set[stream].slot;
            images[stream].device_frame_id = set[stream].capture_id;
            if (set[stream].start_of_frame_ns != 0)
            {
                images[stream].device_time_ns = static_cast<std::int64_t>(set[stream].start_of_frame_ns);
            }
            timeline.sdk_ready_ns = std::max(timeline.sdk_ready_ns, set[stream].ready_ns);
        }
        // The capture time is the first sensor's start of frame, on the host's clock, where
        // the board's counter can be placed on it.
        if (set[0].start_of_frame_ns != 0)
        {
            const std::optional<std::int64_t> capture_ns = m_clock.time_of(set[0].start_of_frame_ns);
            if (capture_ns && *capture_ns <= timeline.sdk_ready_ns &&
                timeline.sdk_ready_ns - *capture_ns < OLDEST_CAPTURE_NS)
            {
                timeline.capture_ns = *capture_ns;
            }
        }
        if (timeline.capture_ns == TIME_UNKNOWN)
        {
            ++m_untimed;
        }
        output.publish({ images.data(), set.size() }, timeline);
        m_published_ns = now_ns();
        ++m_frame_sets;
    }

    std::string m_id;
    std::shared_ptr<ArgusSystem> m_system;
    Wanted m_controls;
    std::shared_ptr<spdlog::logger> m_logger;
    GroupDescription m_group;
    std::uint64_t m_frame_duration_ns = 0;
    std::vector<std::unique_ptr<Eye>> m_eyes; // one per stream

    bool m_prepared = false; // between start() and stop(): the sessions have what a capture needs

    std::mutex m_buffers_mutex; // guards m_capturing and, with it, handing buffers to Argus from other threads
    bool m_capturing = false;

    std::mutex m_pair_mutex; // guards m_pairs and m_offset_logged, and keeps the frame sets of a pair in order
    PairMatcher<Captured> m_pairs{ 0 }; // a pair's images until their partners come
    bool m_offset_logged = false; // how far apart the pair's sensors begin their frames was said

    // The thread that publishes only: one sensor's own, or a pair's under m_pair_mutex.
    HostClock m_clock;

    // The first sensor's thread only: the images counted for the rate check, and the start of
    // frame and the capture it counts from.
    int m_rate_images = 0;
    std::uint64_t m_rate_from_ns = 0;
    std::uint64_t m_rate_from_capture = 0;

    std::atomic<std::uint64_t> m_unpaired{ 0 };
    std::atomic<std::uint64_t> m_unreadable{ 0 }; // images Argus said nothing of, since the last log
    std::atomic<std::uint64_t> m_untimed{ 0 }; // frame sets without a capture time, since the last log
    std::atomic<std::uint64_t> m_refused{ 0 }; // buffers Argus did not take back, since the last log
    std::atomic<std::uint64_t> m_frame_sets{ 0 }; // published since the camera started
    std::atomic<std::int64_t> m_published_ns{ 0 }; // when the last one was, or when the camera started
    std::atomic<bool> m_stopping{ false };
    std::atomic<bool> m_lost{ false };
};

// What Argus has open, for as long as a camera of the plugin uses it: made for the first
// camera that is opened, and again once every camera has let go of it.
using SharedSystem = std::weak_ptr<ArgusSystem>;

std::vector<OpenedCamera> open(std::span<const CameraConfig> cameras, SharedSystem& shared)
{
    // What is wrong with the configuration as written stops the plugin, before Argus is
    // asked for anything.
    std::vector<Wanted> wanted;
    for (const CameraConfig& camera : cameras)
    {
        wanted.push_back(read_options(camera));
        // A sensor is one camera's: two sessions on it take its images from each other.
        for (std::size_t other = 0; other + 1 < wanted.size(); ++other)
        {
            for (const std::uint32_t device : wanted.back().devices)
            {
                if (std::ranges::find(wanted[other].devices, device) != wanted[other].devices.end())
                {
                    OptionReader(camera).fail("sensor " + std::to_string(device) + " is already a sensor of camera '" +
                                              cameras[other].id + "'");
                }
            }
        }
    }
    std::vector<OpenedCamera> opened;
    std::shared_ptr<ArgusSystem> system = shared.lock();
    for (std::size_t i = 0; i < cameras.size(); ++i)
    {
        try
        {
            if (!system)
            {
                system = std::make_shared<ArgusSystem>();
                shared = system;
            }
            opened.push_back({ std::make_unique<ArgusSource>(cameras[i].id, wanted[i], system), {} });
        }
        catch (const std::exception& absent)
        {
            // Argus cannot be reached, or the sensor is not as the camera names it.
            opened.push_back({ nullptr, absent.what() });
        }
    }
    return opened;
}

} // namespace

Backend argus_backend()
{
    const auto shared = std::make_shared<SharedSystem>();
    // No looking for cameras: the sensors on a board's CSI ports are what its device tree says,
    // and which of them are a pair is for the configuration to say.
    return { BACKEND_NAME, "cameras on a Jetson's CSI ports through Argus",
             [shared](std::span<const CameraConfig> cameras) { return open(cameras, *shared); } };
}

} // namespace plugins::camera_argus
