// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_zed/zed_backend.hpp"

#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#include <log_bridge/logger.hpp>
#include <sl/Camera.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <cuda.h>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace plugins::camera_zed
{

using core::camera::Backend;
using core::camera::CameraConfig;
using core::camera::CameraSource;
using core::camera::DistortionModel;
using core::camera::FrameOutput;
using core::camera::FrameTimeline;
using core::camera::GroupDescription;
using core::camera::ImageInfo;
using core::camera::ImuDescription;
using core::camera::ImuSample;
using core::camera::Intrinsics;
using core::camera::MemoryKind;
using core::camera::OpenedCamera;
using core::camera::OptionReader;
using core::camera::PixelFormat;
using core::camera::Pose;
using core::camera::Shutter;
using core::camera::StreamDescription;
using core::camera::WritableImage;

namespace
{

constexpr const char* BACKEND_NAME = "zed";
constexpr std::size_t EYES = 2;
constexpr std::array<sl::VIEW, EYES> VIEWS = { sl::VIEW::LEFT, sl::VIEW::RIGHT };
constexpr std::array<const char*, EYES> EYE_NAMES = { "left", "right" };

// A capture time older than this against the host's clock is not believed.
constexpr std::int64_t OLDEST_CAPTURE_NS = 2'000'000'000;

constexpr float RADIANS_PER_DEGREE = 3.14159265358979323846F / 180.0F;

// The SDK takes the closest rate a resolution has, so asking for more than any has gives the
// resolution's highest. Asking for 0 gives 30 whatever the resolution.
constexpr std::uint32_t HIGHEST_RATE = 120;

std::int64_t clock_ns(clockid_t clock)
{
    timespec now{};
    clock_gettime(clock, &now);
    return static_cast<std::int64_t>(now.tv_sec) * 1'000'000'000 + now.tv_nsec;
}

std::string text_of(sl::ERROR_CODE code)
{
    return sl::toString(code).c_str();
}

// The SDK's time for something, which it gives on the wall clock, on the host's monotonic
// clock. Nothing when that time lies in the future or too far back to be believed.
std::optional<std::int64_t> monotonic_of(std::int64_t device_time_ns, std::int64_t monotonic_ns, std::int64_t wall_ns)
{
    const std::int64_t age_ns = wall_ns - device_time_ns;
    if (device_time_ns <= 0 || age_ns < 0 || age_ns >= OLDEST_CAPTURE_NS)
    {
        return std::nullopt;
    }
    return monotonic_ns - age_ns;
}

// Where the SDK says something is, as it gives it: in metres, in the frame of the left eye.
Pose pose_of(const sl::Transform& transform)
{
    const sl::Translation position = transform.getTranslation();
    const sl::Orientation orientation = transform.getOrientation();
    return { { position.x, position.y, position.z }, { orientation.x, orientation.y, orientation.z, orientation.w } };
}

// A grab that keeps failing this many times in a row means the camera is lost, whatever the
// SDK calls the failure.
constexpr int LOST_AFTER_FAILURES = 10;

// The codes with which the SDK says the camera itself is gone.
bool says_gone(sl::ERROR_CODE code)
{
    return code == sl::ERROR_CODE::CAMERA_NOT_DETECTED || code == sl::ERROR_CODE::CAMERA_REBOOTING ||
           code == sl::ERROR_CODE::CAMERA_NOT_INITIALIZED || code == sl::ERROR_CODE::FAILURE;
}

// The camera cannot be opened now: not plugged in, held by another process, refused by the
// SDK. The plugin runs without it.
class CameraNotThere : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

std::optional<sl::RESOLUTION> resolution_named(const std::string& name)
{
    static const std::map<std::string, sl::RESOLUTION> RESOLUTIONS = {
        { "auto", sl::RESOLUTION::AUTO },     { "hd2k", sl::RESOLUTION::HD2K },
        { "hd1536", sl::RESOLUTION::HD1536 }, { "hd1200", sl::RESOLUTION::HD1200 },
        { "hd1080", sl::RESOLUTION::HD1080 }, { "hd720", sl::RESOLUTION::HD720 },
        { "svga", sl::RESOLUTION::SVGA },     { "vga", sl::RESOLUTION::VGA },
    };
    const auto found = RESOLUTIONS.find(name);
    return found == RESOLUTIONS.end() ? std::nullopt : std::optional(found->second);
}

// A device's primary context: where the camera library's pools are, and what the SDK is given
// to work in so that it can write into them.
class PrimaryContext
{
public:
    explicit PrimaryContext(std::uint32_t gpu)
    {
        CUdevice device = 0;
        if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, static_cast<int>(gpu)) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxRetain(&m_context, device) != CUDA_SUCCESS)
        {
            throw std::runtime_error("CUDA device " + std::to_string(gpu) + " cannot be used");
        }
        m_device = device;
    }

    ~PrimaryContext()
    {
        cuDevicePrimaryCtxRelease(m_device);
    }

    PrimaryContext(const PrimaryContext&) = delete;
    PrimaryContext& operator=(const PrimaryContext&) = delete;

    CUcontext get() const
    {
        return m_context;
    }

private:
    CUdevice m_device = 0;
    CUcontext m_context = nullptr;
};

// How a model's sensors expose an image, as Stereolabs says of the model. A model that is
// not here is described with an unknown shutter.
Shutter shutter_of(sl::MODEL model)
{
    switch (model)
    {
    case sl::MODEL::ZED:
    case sl::MODEL::ZED_M:
    case sl::MODEL::ZED2:
    case sl::MODEL::ZED2i:
        return Shutter::ROLLING;
    case sl::MODEL::ZED_X:
    case sl::MODEL::ZED_XM:
        return Shutter::GLOBAL;
    default:
        return Shutter::UNKNOWN;
    }
}

// One per device, shared by the cameras that work on it.
using Contexts = std::map<std::uint32_t, std::shared_ptr<PrimaryContext>>;

// The serial number of the camera each id was opened as, for as long as the backend is used.
using Serials = std::map<std::string, std::uint32_t>;

class ZedSource final : public CameraSource
{
public:
    /**
     * @throws std::invalid_argument for an option the backend does not accept.
     * @throws CameraNotThere if the SDK cannot open the camera.
     */
    ZedSource(const CameraConfig& config, Contexts& contexts, Serials& serials)
        : m_id(config.id), m_logger(isaaccapture::Logger::get("isaaccapture.camera.ZedSource"))
    {
        OptionReader options(config);
        std::uint32_t serial = options.number("serial", 0, 0, std::numeric_limits<std::uint32_t>::max());
        const std::string resolution_name = options.text("resolution", "auto");
        const std::uint32_t fps = options.number("fps", HIGHEST_RATE, 1, HIGHEST_RATE);
        const std::string memory_name = options.text("memory", "gpu");
        const std::uint32_t gpu = options.number("gpu", 0, 0, 255);
        const std::string imu_name = options.text("imu", "off");
        options.finish();

        const std::optional<sl::RESOLUTION> resolution = resolution_named(resolution_name);
        if (!resolution)
        {
            options.fail("option 'resolution' is '" + resolution_name +
                         "'; it takes auto, hd2k, hd1536, hd1200, hd1080, hd720, svga or vga");
        }
        if (memory_name != "gpu" && memory_name != "host")
        {
            options.fail("option 'memory' is '" + memory_name + "'; it takes gpu or host");
        }
        if (imu_name != "on" && imu_name != "off")
        {
            options.fail("option 'imu' is '" + imu_name + "'; it takes on or off");
        }
        m_on_gpu = memory_name == "gpu";
        // The SDK works on a GPU wherever the frames go, so the device has to be there.
        core::camera::CudaDeviceUuid device = {};
        try
        {
            device = core::camera::cuda_device_uuid(gpu);
            std::shared_ptr<PrimaryContext>& context = contexts[gpu];
            if (!context)
            {
                context = std::make_shared<PrimaryContext>(gpu);
            }
            m_context = context;
        }
        catch (const std::runtime_error& error)
        {
            options.fail(error.what());
        }

        // A camera that names no serial is the first one the SDK finds, and from then on that
        // one: its readers have that camera's lenses, so another one is not taken for it.
        if (const auto opened_as = serials.find(m_id); serial == 0 && opened_as != serials.end())
        {
            serial = opened_as->second;
        }

        sl::InitParameters init;
        init.camera_resolution = *resolution;
        init.camera_fps = static_cast<int>(fps);
        init.depth_mode = sl::DEPTH_MODE::NONE;
        // For where the SDK says the right eye and the inertial sensor are.
        init.coordinate_units = sl::UNIT::METER;
        init.coordinate_system = sl::COORDINATE_SYSTEM::IMAGE;
        init.sdk_gpu_id = static_cast<int>(gpu);
        init.sdk_cuda_ctx = m_context->get();
        init.sdk_verbose = 0;
        if (serial != 0)
        {
            init.input.setFromSerialNumber(serial);
        }
        if (const sl::ERROR_CODE opened = m_camera.open(init); opened > sl::ERROR_CODE::SUCCESS)
        {
            throw CameraNotThere((serial != 0 ? "the ZED camera with serial " + std::to_string(serial) : "a ZED camera") +
                                 " could not be opened: " + text_of(opened));
        }

        const sl::CameraInformation information = m_camera.getCameraInformation();
        serials[m_id] = information.serial_number;
        const auto width = static_cast<std::uint32_t>(information.camera_configuration.resolution.width);
        const auto height = static_cast<std::uint32_t>(information.camera_configuration.resolution.height);
        // The views are rectified: each is an ideal pinhole, and the right eye is the left one
        // moved along the baseline. The camera's reference frame is the left eye's.
        const sl::CalibrationParameters& calibration = information.camera_configuration.calibration_parameters;
        const std::array<const sl::CameraParameters*, EYES> lenses = { &calibration.left_cam, &calibration.right_cam };
        const std::array<Pose, EYES> poses = { Pose{}, pose_of(calibration.stereo_transform) };
        m_group.id = m_id;
        for (std::size_t eye = 0; eye < EYES; ++eye)
        {
            StreamDescription stream;
            stream.id = m_id + "/" + EYE_NAMES[eye];
            stream.intrinsics = Intrinsics{ lenses[eye]->fx, lenses[eye]->fy,       lenses[eye]->cx,
                                            lenses[eye]->cy, DistortionModel::NONE, {} };
            stream.pose = poses[eye];
            // No capture moment: the SDK's time for an image is when it was whole in the
            // host's memory, which is none of its exposure's.
            stream.shutter = shutter_of(information.camera_model);
            stream.pixel_format = PixelFormat::BGRA8;
            stream.width = width;
            stream.height = height;
            stream.plane_count = 1;
            stream.planes[0] = { 0, width * 4 };
            stream.slot_bytes = static_cast<std::uint64_t>(width) * 4 * height;
            stream.frame_rate = information.camera_configuration.fps;
            if (m_on_gpu)
            {
                stream.memory = MemoryKind::CUDA;
                stream.cuda_device = device;
            }
            m_group.streams.push_back(stream);
        }
        // The first ZED has no inertial sensor. The rate is the sensor's own; the SDK has no
        // setting for it.
        sl::SensorsConfiguration sensors = information.sensors_configuration;
        const float imu_rate = sensors.accelerometer_parameters.sampling_rate;
        if (imu_name == "on" && sensors.isSensorAvailable(sl::SENSOR_TYPE::ACCELEROMETER) &&
            sensors.isSensorAvailable(sl::SENSOR_TYPE::GYROSCOPE) && imu_rate > 0.0F)
        {
            m_group.imu = ImuDescription{ imu_rate, 0, pose_of(sensors.camera_imu_transform) };
        }
        m_logger->info("camera '{}': {} with serial {}, {}x{} at {:.0f} fps{}", m_id,
                       sl::toString(information.camera_model).c_str(), information.serial_number, width, height,
                       information.camera_configuration.fps,
                       m_group.imu ? ", inertial sensor at " + std::to_string(static_cast<int>(imu_rate)) + " Hz" : "");
    }

    ~ZedSource() override
    {
        stop();
        m_camera.close();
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
        m_thread = std::thread([this, &output] { on_thread([&] { run(output); }); });
        if (m_group.imu)
        {
            m_imu_thread = std::thread([this, &output] { on_thread([&] { measure(output); }); });
        }
    }

    void stop() override
    {
        if (!m_thread.joinable())
        {
            return;
        }
        m_stopping = true;
        m_thread.join();
        if (m_imu_thread.joinable())
        {
            m_imu_thread.join();
        }
    }

    bool lost() const override
    {
        return m_lost;
    }

private:
    // What one of the camera's threads does. An error does not leave the thread: the camera
    // counts as lost, and the plugin opens it again.
    template <typename Work>
    void on_thread(const Work& work)
    {
        try
        {
            work();
        }
        catch (const std::exception& error)
        {
            m_logger->error("camera '{}' stopped: {}", m_id, error.what());
            m_lost = true;
        }
    }

    // Hands over the samples of the inertial sensor as they come. The SDK is asked for its
    // newest sample twice in a sample's time; a sample is new when its time is. Its batch of
    // a frame's samples has the same ones, a frame or two later.
    void measure(FrameOutput& output)
    {
        const std::chrono::duration<double> period(1.0 / m_group.imu->rate);
        const auto pause = std::chrono::duration_cast<std::chrono::nanoseconds>(period / 2);
        sl::SensorsData data;
        std::int64_t newest_ns = 0;
        while (!m_stopping && !m_lost)
        {
            std::this_thread::sleep_for(pause);
            if (m_camera.getSensorsData(data, sl::TIME_REFERENCE::CURRENT) != sl::ERROR_CODE::SUCCESS ||
                !data.imu.is_available)
            {
                continue;
            }
            const auto device_time_ns = static_cast<std::int64_t>(data.imu.timestamp.getNanoseconds());
            if (device_time_ns <= newest_ns)
            {
                continue;
            }
            newest_ns = device_time_ns;
            const std::int64_t now_ns = clock_ns(CLOCK_MONOTONIC);
            ImuSample sample;
            sample.time_ns = monotonic_of(device_time_ns, now_ns, clock_ns(CLOCK_REALTIME)).value_or(now_ns);
            sample.device_time_ns = device_time_ns;
            sample.acceleration = { data.imu.linear_acceleration.x, data.imu.linear_acceleration.y,
                                    data.imu.linear_acceleration.z };
            // The SDK gives degrees per second.
            sample.angular_velocity = { data.imu.angular_velocity.x * RADIANS_PER_DEGREE,
                                        data.imu.angular_velocity.y * RADIANS_PER_DEGREE,
                                        data.imu.angular_velocity.z * RADIANS_PER_DEGREE };
            output.add_imu({ &sample, 1 });
        }
    }

    void run(FrameOutput& output)
    {
        // The wait before publishing is on this thread, in the context the SDK works in.
        cuCtxSetCurrent(m_context->get());
        sl::RuntimeParameters runtime;
        runtime.enable_depth = false;
        std::array<ImageInfo, EYES> images;
        bool delivering = true;
        int failures = 0; // grabs in a row that gave no frame
        sl::ERROR_CODE flagged = sl::ERROR_CODE::SUCCESS; // the warning the SDK's frames come with
        std::uint64_t frame = 0;
        constexpr std::int64_t slow_stage_ns = 250000000;
        const auto slow_grab_ns =
            std::max(slow_stage_ns, static_cast<std::int64_t>(2e9 / m_group.streams.front().frame_rate));
        while (!m_stopping)
        {
            const auto grab_begin = clock_ns(CLOCK_MONOTONIC);
            const sl::ERROR_CODE grabbed = m_camera.grab(runtime);
            FrameTimeline timeline;
            timeline.sdk_ready_ns = clock_ns(CLOCK_MONOTONIC);
            if (grabbed <= sl::ERROR_CODE::SUCCESS && grabbed != sl::ERROR_CODE::CAMERA_REBOOTING &&
                timeline.sdk_ready_ns - grab_begin > slow_grab_ns)
                m_logger->warn("camera '{}' slow grab: {:.2f} ms, result={}", m_id,
                               (timeline.sdk_ready_ns - grab_begin) / 1e6, text_of(grabbed));
            const std::int64_t wall_ns = clock_ns(CLOCK_REALTIME);
            // Codes below SUCCESS come with a frame, except while the camera reboots.
            if (grabbed > sl::ERROR_CODE::SUCCESS || grabbed == sl::ERROR_CODE::CAMERA_REBOOTING)
            {
                if (delivering)
                {
                    delivering = false;
                    m_logger->warn("camera '{}' stopped delivering frames: {}", m_id, text_of(grabbed));
                }
                // Gone, or as good as: the plugin lets go of the camera and opens it again
                // when it is back. A failure that passes is waited out here.
                if (says_gone(grabbed) || ++failures >= LOST_AFTER_FAILURES)
                {
                    m_lost = true;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            failures = 0;
            if (!delivering)
            {
                // The camera was not opened again, so this is no restart: readers see the gap
                // in the capture times, in the generation they were in.
                delivering = true;
                m_logger->info("camera '{}' delivers frames again", m_id);
            }
            if (grabbed != flagged)
            {
                flagged = grabbed;
                if (grabbed == sl::ERROR_CODE::SUCCESS)
                {
                    m_logger->info("camera '{}': the SDK no longer flags its frames", m_id);
                }
                else
                {
                    m_logger->warn("camera '{}': the SDK flags its frames: {}", m_id, text_of(grabbed));
                }
            }
            ++frame;

            // The SDK stamps an image on the wall clock; the timeline is on the monotonic one.
            const auto device_time_ns =
                static_cast<std::int64_t>(m_camera.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds());
            if (const std::optional<std::int64_t> captured = monotonic_of(device_time_ns, timeline.sdk_ready_ns, wall_ns))
            {
                timeline.capture_ns = *captured;
            }
            const std::uint32_t flags = grabbed == sl::ERROR_CODE::SUCCESS ?
                                            0u :
                                            static_cast<std::uint32_t>(core::camera::IMAGE_FLAG_SDK_WARNING);
            const auto write_begin = clock_ns(CLOCK_MONOTONIC);
            const bool written = write(output, images);
            const auto write_end = clock_ns(CLOCK_MONOTONIC);
            if (write_end - write_begin > slow_stage_ns)
                m_logger->warn("camera '{}' slow retrieve/synchronize: {:.2f} ms, written={}", m_id,
                               (write_end - write_begin) / 1e6, written);
            if (written)
            {
                for (ImageInfo& image : images)
                {
                    image.flags = flags;
                    image.device_frame_id = frame;
                    image.device_time_ns = device_time_ns;
                }
                output.publish(images, timeline);
                const auto published = clock_ns(CLOCK_MONOTONIC);
                if (published - write_end > slow_stage_ns)
                    m_logger->warn("camera '{}' slow publish: {:.2f} ms", m_id, (published - write_end) / 1e6);
            }
        }
    }

    // Has the SDK write both eyes into free slots. False when the frame set is dropped: a
    // stream has no free slot, or the SDK did not deliver an image.
    bool write(FrameOutput& output, std::array<ImageInfo, EYES>& images)
    {
        const StreamDescription& stream = m_group.streams.front();
        for (std::size_t eye = 0; eye < EYES; ++eye)
        {
            const std::optional<WritableImage> slot = output.acquire(eye);
            bool written = false;
            if (slot)
            {
                images[eye] = {};
                images[eye].slot = slot->slot;
                // The slot is wrapped, not copied into: the SDK writes the image where readers
                // will look at it.
                auto* const target = m_on_gpu ? reinterpret_cast<sl::uchar1*>(slot->cuda) :
                                                reinterpret_cast<sl::uchar1*>(slot->data.data());
                const sl::MEM memory = m_on_gpu ? sl::MEM::GPU : sl::MEM::CPU;
                sl::Mat image(
                    stream.width, stream.height, sl::MAT_TYPE::U8_C4, target, stream.planes[0].stride_bytes, memory);
                written = m_camera.retrieveImage(image, VIEWS[eye], memory) <= sl::ERROR_CODE::SUCCESS &&
                          image.getPtr<sl::uchar1>(memory) == target;
            }
            if (!written)
            {
                abandon(output, images, eye + (slot ? 1 : 0));
                return false;
            }
        }
        // Readers are other processes: the images are published when the device has them.
        if (m_on_gpu && cuCtxSynchronize() != CUDA_SUCCESS)
        {
            abandon(output, images, EYES);
            return false;
        }
        return true;
    }

    // Gives back the slots taken for the first `count` eyes of a frame set that is dropped,
    // without the wait for the device: the image written there next is this camera's own, and
    // none is published before that wait, which is for all the context has in flight.
    static void abandon(FrameOutput& output, const std::array<ImageInfo, EYES>& images, std::size_t count)
    {
        for (std::size_t eye = 0; eye < count; ++eye)
        {
            output.abandon(eye, images[eye].slot);
        }
    }

    std::string m_id;
    std::shared_ptr<spdlog::logger> m_logger;
    std::shared_ptr<PrimaryContext> m_context;
    sl::Camera m_camera;
    GroupDescription m_group;
    bool m_on_gpu = true;
    std::thread m_thread;
    std::thread m_imu_thread; // for a camera with an inertial sensor
    std::atomic<bool> m_stopping{ false };
    std::atomic<bool> m_lost{ false };
};

std::vector<OpenedCamera> open(std::span<const CameraConfig> cameras, Serials& serials)
{
    Contexts contexts;
    std::vector<OpenedCamera> opened;
    for (const CameraConfig& camera : cameras)
    {
        try
        {
            opened.push_back({ std::make_unique<ZedSource>(camera, contexts, serials), {} });
        }
        catch (const CameraNotThere& absent)
        {
            opened.push_back({ nullptr, absent.what() });
        }
    }
    return opened;
}

// The cameras the SDK lists as free to open, each named after its serial number.
std::vector<CameraConfig> discover()
{
    std::vector<CameraConfig> found;
    for (const sl::DeviceProperties& device : sl::Camera::getDeviceList())
    {
        if (device.camera_state == sl::CAMERA_STATE::AVAILABLE)
        {
            const std::string serial = std::to_string(device.serial_number);
            found.push_back({ "zed-" + serial, BACKEND_NAME, { { "serial", serial } } });
        }
    }
    return found;
}

} // namespace

Backend zed_backend()
{
    const auto serials = std::make_shared<Serials>();
    return { BACKEND_NAME, "Stereolabs stereo cameras through the ZED SDK",
             [serials](std::span<const CameraConfig> cameras) { return open(cameras, *serials); }, discover };
}

} // namespace plugins::camera_zed
