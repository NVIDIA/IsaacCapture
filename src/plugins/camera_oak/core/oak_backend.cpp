// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_oak/oak_backend.hpp"

#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#include <depthai/depthai.hpp>
#include <log_bridge/logger.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace plugins::camera_oak
{

using core::camera::Backend;
using core::camera::CameraConfig;
using core::camera::CameraSource;
using core::camera::CaptureMoment;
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
using core::camera::PlaneSize;
using core::camera::Pose;
using core::camera::Shutter;
using core::camera::StreamDescription;
using core::camera::WritableImage;

namespace
{

constexpr const char* BACKEND_NAME = "oak";
constexpr const char* IMU_NAME = "inertial"; // what the camera that publishes the inertial sensor has taken

// Frames the SDK keeps per sensor before it drops the oldest: enough to pair two eyes that
// arrive a little apart, few enough that nothing old is published.
constexpr unsigned int QUEUE_DEPTH = 4;

// A capture time older than this against the host's clock is not believed.
constexpr std::int64_t OLDEST_CAPTURE_NS = 2'000'000'000;

constexpr std::chrono::seconds UNPAIRED_LOG_INTERVAL(10);

// How long a device may take to send a sensor's first image.
constexpr std::chrono::seconds FIRST_IMAGE(5);

// How long a camera that runs may send no frame set before its device counts as lost: this
// long, or four frame periods if that is longer.
constexpr std::chrono::milliseconds SILENCE(2000);

// The sensor whose frame is the reference frame of every camera of a device: the left one.
constexpr dai::CameraBoardSocket REFERENCE_SENSOR = dai::CameraBoardSocket::CAM_B;

// Samples of the inertial sensor the SDK keeps before it drops the oldest.
constexpr unsigned int IMU_QUEUE_DEPTH = 64;

// The most samples a second the device's inertial sensors give together.
constexpr std::uint32_t HIGHEST_IMU_RATE = 500;

using SteadyTime = std::chrono::time_point<std::chrono::steady_clock, std::chrono::steady_clock::duration>;

std::int64_t ns_of(SteadyTime time)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

// The camera cannot be opened now: not plugged in, held by another process. The plugin runs
// without it.
class CameraNotThere : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

// Where the device's calibration says something is: a transformation into the reference
// sensor's frame, four rows of four, with the translation in centimetres.
Pose pose_of(const std::vector<std::vector<float>>& matrix)
{
    const auto at = [&matrix](std::size_t row, std::size_t column)
    { return static_cast<double>(matrix.at(row).at(column)); };
    Pose pose;
    pose.position = { at(0, 3) / 100.0, at(1, 3) / 100.0, at(2, 3) / 100.0 };
    // The rotation as a quaternion, taken from the largest of its four parts so that nothing
    // small is divided by.
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 0.0;
    const double trace = at(0, 0) + at(1, 1) + at(2, 2);
    if (trace > 0.0)
    {
        w = std::sqrt(trace + 1.0) / 2.0;
        x = (at(2, 1) - at(1, 2)) / (4.0 * w);
        y = (at(0, 2) - at(2, 0)) / (4.0 * w);
        z = (at(1, 0) - at(0, 1)) / (4.0 * w);
    }
    else if (at(0, 0) > at(1, 1) && at(0, 0) > at(2, 2))
    {
        x = std::sqrt(1.0 + at(0, 0) - at(1, 1) - at(2, 2)) / 2.0;
        w = (at(2, 1) - at(1, 2)) / (4.0 * x);
        y = (at(0, 1) + at(1, 0)) / (4.0 * x);
        z = (at(0, 2) + at(2, 0)) / (4.0 * x);
    }
    else if (at(1, 1) > at(2, 2))
    {
        y = std::sqrt(1.0 + at(1, 1) - at(0, 0) - at(2, 2)) / 2.0;
        w = (at(0, 2) - at(2, 0)) / (4.0 * y);
        x = (at(0, 1) + at(1, 0)) / (4.0 * y);
        z = (at(1, 2) + at(2, 1)) / (4.0 * y);
    }
    else
    {
        z = std::sqrt(1.0 + at(2, 2) - at(0, 0) - at(1, 1)) / 2.0;
        w = (at(1, 0) - at(0, 1)) / (4.0 * z);
        x = (at(0, 2) + at(2, 0)) / (4.0 * z);
        y = (at(1, 2) + at(2, 1)) / (4.0 * z);
    }
    // A calibration's rotation is not exactly one; the quaternion is made so.
    const double length = std::sqrt(x * x + y * y + z * z + w * w);
    pose.orientation = { x / length, y / length, z / length, w / length };
    return pose;
}

// What an image's own record of how it was made says of its lens. The device crops and
// scales a sensor's image to the size asked for, and only the image says how. Nothing when
// the record is not a lens, as that of a device which was never calibrated.
std::optional<Intrinsics> intrinsics_of(const dai::ImgFrame& frame)
{
    const auto matrix = frame.transformation.getIntrinsicMatrix();
    Intrinsics intrinsics{ matrix[0][0], matrix[1][1], matrix[0][2], matrix[1][2], DistortionModel::UNKNOWN, {} };
    std::vector<float> coefficients = frame.transformation.getDistortionCoefficients();
    switch (frame.transformation.getDistortionModel())
    {
    case dai::CameraModel::Perspective:
    {
        // OpenCV's list ends after 4, 5, 8, 12 or 14 coefficients. One that ends elsewhere is
        // filled up with zeros, which change nothing.
        intrinsics.distortion_model = DistortionModel::OPENCV;
        std::size_t count = core::camera::MAX_DISTORTION_COEFFICIENTS;
        for (const std::size_t length : std::initializer_list<std::size_t>{ 4, 5, 8, 12 })
        {
            if (coefficients.size() <= length)
            {
                count = length;
                break;
            }
        }
        coefficients.resize(count);
        break;
    }
    case dai::CameraModel::Fisheye:
        intrinsics.distortion_model = DistortionModel::FISHEYE;
        coefficients.resize(4);
        break;
    default:
        coefficients.clear(); // a model the camera library has no name for: the pinhole alone
        break;
    }
    intrinsics.distortion.assign(coefficients.begin(), coefficients.end());
    const auto is_number = [](double value) { return std::isfinite(value); };
    const bool pinhole = is_number(intrinsics.fx) && is_number(intrinsics.fy) && intrinsics.fx > 0.0 &&
                         intrinsics.fy > 0.0 && is_number(intrinsics.cx) && is_number(intrinsics.cy);
    if (!pinhole || !std::all_of(intrinsics.distortion.begin(), intrinsics.distortion.end(), is_number))
    {
        return std::nullopt;
    }
    return intrinsics;
}

// How a sensor exposes an image, by the name the device gives it: the sensors OAK cameras
// are built with, as their data sheets say. One that is not here has an unknown shutter.
Shutter shutter_of(const std::string& sensor)
{
    for (const char* global : { "OV9282", "OV9782", "OV7251", "AR0234" })
    {
        if (sensor == global)
        {
            return Shutter::GLOBAL;
        }
    }
    for (const char* rolling : { "IMX378", "IMX214", "IMX462", "IMX477", "IMX577", "IMX582", "IMX586" })
    {
        if (sensor == rolling)
        {
            return Shutter::ROLLING;
        }
    }
    return Shutter::UNKNOWN;
}

// One sensor of a device as a stream: what it is called, and what the device is asked for.
struct SensorStream
{
    const char* name;
    dai::CameraBoardSocket socket;
};

// What a camera publishes: the stereo pair, whose two sensors are captured together, or the
// colour sensor.
struct Sensors
{
    const char* name;
    std::vector<SensorStream> streams;
    PixelFormat pixel_format;
    dai::ImgFrame::Type frame_type;
};

const Sensors& sensors_named(const std::string& name, OptionReader& options)
{
    static const std::vector<Sensors> SENSORS = {
        { "stereo",
          { { "left", dai::CameraBoardSocket::CAM_B }, { "right", dai::CameraBoardSocket::CAM_C } },
          PixelFormat::GRAY8,
          dai::ImgFrame::Type::GRAY8 },
        { "color", { { "color", dai::CameraBoardSocket::CAM_A } }, PixelFormat::NV12, dai::ImgFrame::Type::NV12 },
    };
    for (const Sensors& sensors : SENSORS)
    {
        if (name == sensors.name)
        {
            return sensors;
        }
    }
    options.fail("option 'sensor' is '" + name + "'; it takes stereo or color");
}

// One device, with what its cameras asked it to send. A device has several sensors and one
// connection, so the cameras that are on it share this.
class OakDevice
{
public:
    // Throws what DepthAI throws when the device cannot be connected to.
    explicit OakDevice(const dai::DeviceInfo& info)
        : m_device(std::make_shared<dai::Device>(info)), m_pipeline(m_device), m_id(m_device->getDeviceId())
    {
        // The SDK would connect again by itself to a device that went away, on a thread of
        // its own, while the plugin lets go of the device and connects to it again. Only the
        // plugin does: a device that is gone stays closed, and the SDK says here that it is.
        // The SDK can then close the device itself, before the plugin does. What the
        // callback holds is shared with the SDK's thread, which may still run while this
        // object goes.
        m_device->setMaxReconnectionAttempts(
            0,
            [lost = m_lost, connection = m_device->getConnection()](dai::Device::ReconnectionStatus)
            {
                connection->setRebootOnDestruction(false);
                *lost = true;
            });
    }

    // The device stops sending when the last of its cameras is gone.
    ~OakDevice()
    {
        try
        {
            // A device that is gone is closed first: its pipeline's threads then give up at
            // once, where they otherwise wait many seconds for it.
            if (*m_lost)
            {
                m_device->close();
            }
            m_pipeline.stop();
            // Its threads are waited for. One that still runs when the device is let go of,
            // as after the device went away, ends up destroying the pipeline from inside
            // itself, which ends the process.
            m_pipeline.wait();
        }
        catch (const std::exception& error)
        {
            isaaccapture::Logger::get("isaaccapture.camera.OakSource")
                ->warn("the OAK camera '{}' did not stop cleanly: {}", m_id, error.what());
        }
    }

    OakDevice(const OakDevice&) = delete;
    OakDevice& operator=(const OakDevice&) = delete;

    const std::string& id() const
    {
        return m_id;
    }

    dai::Device& device()
    {
        return *m_device;
    }

    // Whether the device is gone. Its cameras find out one at a time and say so together, so
    // that the plugin lets go of them all and connects to the device once when it is back.
    bool lost() const
    {
        return *m_lost;
    }

    // From here on the device is not told to restart when its connection is closed, by the
    // plugin or by the SDK: its link is down, and the SDK's reset of a link that is going
    // down calls through a null pointer now and then, and waits seconds for the device to
    // return when it does not.
    void mark_lost()
    {
        m_device->getConnection()->setRebootOnDestruction(false);
        *m_lost = true;
    }

    // The camera that has a set of sensors, so that no second one is given them; empty for none.
    std::string holder_of(const std::string& sensors) const
    {
        const auto found =
            std::find_if(m_taken.begin(), m_taken.end(), [&](const auto& entry) { return entry.first == sensors; });
        return found == m_taken.end() ? std::string() : found->second;
    }

    void take(const std::string& sensors, const std::string& camera)
    {
        m_taken.emplace_back(sensors, camera);
    }

    // Asks for one sensor's images. Before start().
    std::shared_ptr<dai::MessageQueue> request(dai::CameraBoardSocket socket,
                                               std::uint32_t width,
                                               std::uint32_t height,
                                               dai::ImgFrame::Type type,
                                               std::uint32_t fps)
    {
        const std::shared_ptr<dai::node::Camera> sensor = m_pipeline.create<dai::node::Camera>();
        sensor->build(socket);
        dai::Node::Output* const output =
            sensor->requestOutput({ width, height }, type, dai::ImgResizeMode::CROP, static_cast<float>(fps));
        return output->createOutputQueue(QUEUE_DEPTH, false);
    }

    // Asks for the samples of the inertial sensor, both instruments at one rate, each as it
    // comes. Before start().
    std::shared_ptr<dai::MessageQueue> request_imu(std::uint32_t rate)
    {
        const std::shared_ptr<dai::node::IMU> imu = m_pipeline.create<dai::node::IMU>();
        imu->enableIMUSensor({ dai::IMUSensor::ACCELEROMETER_RAW, dai::IMUSensor::GYROSCOPE_RAW }, rate);
        imu->setBatchReportThreshold(1);
        imu->setMaxBatchReports(10);
        return imu->out.createOutputQueue(IMU_QUEUE_DEPTH, false);
    }

    // The device begins to send, once all its cameras have asked for what they publish, and
    // sends until the last of them is gone.
    void start()
    {
        m_pipeline.start();
    }

private:
    std::shared_ptr<dai::Device> m_device;
    dai::Pipeline m_pipeline;
    std::string m_id;
    std::vector<std::pair<std::string, std::string>> m_taken; // a set of sensors, and the camera that has it
    std::shared_ptr<std::atomic<bool>> m_lost = std::make_shared<std::atomic<bool>>(false);
};

// What one call of open() works with: the devices that were plugged in and free when its
// first camera needed one, and the ones it has connected to since. The devices are looked
// for once, for all the cameras of the call: a device that came up in the middle of it would
// be found for one of its cameras and not for another, which could then never join it.
struct Devices
{
    std::optional<std::vector<dai::DeviceInfo>> free; // not looked for until a camera's options are accepted
    std::vector<std::shared_ptr<OakDevice>> connected;
};

// The id of the device each camera was opened on, for as long as the backend is used.
using DeviceIds = std::map<std::string, std::string>;

// The device a camera is on: one an earlier camera of this call connected to, or one that is
// plugged in and free. With no id asked for, it is the first there is.
std::shared_ptr<OakDevice> device_for(const std::string& id, Devices& devices)
{
    for (const std::shared_ptr<OakDevice>& device : devices.connected)
    {
        if (id.empty() || device->id() == id)
        {
            return device;
        }
    }
    // Looked for before it is connected to: connecting to a device that is not there blocks.
    // One that is not there yet is found when the plugin looks again.
    if (!devices.free)
    {
        devices.free = dai::Device::getAllAvailableDevices();
    }
    const auto found =
        std::find_if(devices.free->begin(), devices.free->end(),
                     [&id](const dai::DeviceInfo& info) { return id.empty() || info.getDeviceId() == id; });
    if (found == devices.free->end())
    {
        throw CameraNotThere(id.empty() ? "no OAK camera is plugged in and free" :
                                          "the OAK camera '" + id + "' is not plugged in or not free");
    }
    try
    {
        devices.connected.push_back(std::make_shared<OakDevice>(*found));
    }
    catch (const std::exception& error)
    {
        throw CameraNotThere("the OAK camera '" + found->getDeviceId() + "' could not be opened: " + error.what());
    }
    return devices.connected.back();
}

class OakSource final : public CameraSource
{
public:
    /**
     * @throws std::invalid_argument for an option the backend does not accept.
     * @throws CameraNotThere if the device cannot be opened, and what the SDK throws if the
     * device goes away meanwhile.
     */
    OakSource(const CameraConfig& config, Devices& devices, const DeviceIds& opened_on)
        : m_id(config.id), m_logger(isaaccapture::Logger::get("isaaccapture.camera.OakSource"))
    {
        OptionReader options(config);
        std::string device_id = options.text("device", "");
        const std::string sensors_name = options.text("sensor", "stereo");
        const std::uint32_t width = options.number("width", 640, 64, 1280);
        const std::uint32_t height = options.number("height", 400, 64, 800);
        const std::uint32_t fps = options.number("fps", 60, 1, 60);
        const std::string memory_name = options.text("memory", "host");
        const std::uint32_t gpu = options.number("gpu", 0, 0, 255);
        const std::uint32_t imu_rate = options.number("imu", 0, 0, HIGHEST_IMU_RATE);
        options.finish();

        const Sensors& sensors = sensors_named(sensors_name, options);
        if (sensors.pixel_format == PixelFormat::NV12 && (width % 2 != 0 || height % 2 != 0))
        {
            options.fail("the colour sensor's images are nv12, which takes an even width and height");
        }
        if (memory_name == "gpu")
        {
            try
            {
                m_cuda_device = core::camera::cuda_device_uuid(gpu);
            }
            catch (const std::runtime_error& error)
            {
                options.fail(error.what());
            }
            m_on_gpu = true;
        }
        else if (memory_name != "host")
        {
            options.fail("option 'memory' is '" + memory_name + "'; it takes host or gpu");
        }
        else if (config.options.contains("gpu"))
        {
            options.fail("option 'gpu' names the device of memory=gpu; this camera's frames are in host memory");
        }

        // A camera that names no device is on the first one found, and from then on on that
        // one: its readers have that device's lenses, so another one is not taken for it.
        if (const auto known = opened_on.find(m_id); device_id.empty() && known != opened_on.end())
        {
            device_id = known->second;
        }
        m_device = device_for(device_id, devices);
        // Known only once the device is there, so it leaves this camera out and does not stop
        // the plugin: a plugin that was started before the device was plugged in finds out
        // while it serves the other camera.
        if (const std::string holder = m_device->holder_of(sensors.name); !holder.empty())
        {
            throw CameraNotThere("the " + std::string(sensors.name) + " sensor of the OAK camera '" + m_device->id() +
                                 "' is camera '" + holder + "' already");
        }
        if (imu_rate != 0)
        {
            if (const std::string holder = m_device->holder_of(IMU_NAME); !holder.empty())
            {
                throw CameraNotThere("the inertial sensor of the OAK camera '" + m_device->id() + "' is camera '" +
                                     holder + "''s already");
            }
            if (m_device->device().getConnectedIMU() == "NONE")
            {
                throw CameraNotThere("the OAK camera '" + m_device->id() + "' has no inertial sensor");
            }
        }
        try
        {
            for (const SensorStream& stream : sensors.streams)
            {
                m_queues.push_back(m_device->request(stream.socket, width, height, sensors.frame_type, fps));
            }
            if (imu_rate != 0)
            {
                m_imu_queue = m_device->request_imu(imu_rate);
            }
        }
        catch (const std::exception& error)
        {
            throw CameraNotThere("the OAK camera '" + m_device->id() + "' does not give its " + sensors.name +
                                 " sensor at " + std::to_string(width) + "x" + std::to_string(height) + ": " +
                                 error.what());
        }
        m_device->take(sensors.name, m_id);
        if (imu_rate != 0)
        {
            m_device->take(IMU_NAME, m_id);
        }
        // Where the device's calibration puts the sensors, in the frame of the left one. A
        // device without that says nothing of it.
        const dai::CalibrationHandler calibration = m_device->device().readCalibration();
        const auto placed = [&calibration](const auto& transformation) -> std::optional<Pose>
        {
            try
            {
                return pose_of(transformation(calibration));
            }
            catch (const std::exception&)
            {
                return std::nullopt;
            }
        };
        if (imu_rate != 0)
        {
            m_group.imu = ImuDescription{ static_cast<double>(imu_rate), 0,
                                          placed([](const dai::CalibrationHandler& from)
                                                 { return from.getImuToCameraExtrinsics(REFERENCE_SENSOR); }) };
        }

        m_group.id = m_id;
        const std::unordered_map<dai::CameraBoardSocket, std::string> sensor_names =
            m_device->device().getCameraSensorNames();
        for (const SensorStream& sensor : sensors.streams)
        {
            StreamDescription stream;
            stream.id = m_id + "/" + sensor.name;
            if (const auto name = sensor_names.find(sensor.socket); name != sensor_names.end())
            {
                stream.shutter = shutter_of(name->second);
            }
            // DepthAI's time for an image marks the end of its exposure.
            stream.capture_moment = CaptureMoment::EXPOSURE_END;
            stream.pixel_format = sensors.pixel_format;
            stream.width = width;
            stream.height = height;
            stream.plane_count = core::camera::plane_count_of(sensors.pixel_format);
            std::uint64_t offset = 0;
            for (std::uint32_t plane = 0; plane < stream.plane_count; ++plane)
            {
                const PlaneSize size = core::camera::plane_size_of(sensors.pixel_format, width, height, plane);
                stream.planes[plane] = { static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(size.row_bytes) };
                offset += size.row_bytes * size.rows;
            }
            stream.slot_bytes = offset;
            stream.frame_rate = fps;
            stream.pose = placed([&sensor](const dai::CalibrationHandler& from)
                                 { return from.getCameraExtrinsics(sensor.socket, REFERENCE_SENSOR); });
            if (m_on_gpu)
            {
                stream.memory = MemoryKind::CUDA;
                stream.cuda_device = m_cuda_device;
            }
            m_group.streams.push_back(stream);
        }
        // The longest one sensor is waited for before the others' images are given up.
        m_wait = std::max(std::chrono::milliseconds(100), std::chrono::milliseconds(2000 / fps));
        m_silence = std::max(SILENCE, std::chrono::milliseconds(4000 / fps));

        const bool fast = m_device->device().getUsbSpeed() >= dai::UsbSpeed::SUPER;
        m_logger->info("camera '{}': the {} sensor of {} with id {}, {}x{} at {} fps, on USB {}", m_id, sensors.name,
                       m_device->device().getDeviceName(), m_device->id(), width, height, fps,
                       fast ? "3" : "2 or slower");
        if (!fast)
        {
            m_logger->warn("camera '{}' is not on a USB 3 port or cable, and will be late or drop frames", m_id);
        }
    }

    ~OakSource() override
    {
        stop();
    }

    // Takes each sensor's first image, once the device sends, for what it says of its lens:
    // the pinhole of the image as it is published, and the lens's distortion.
    // @throws CameraNotThere if a sensor sends no image, or not the one that was asked for,
    // and what the SDK throws if the device goes away meanwhile.
    void learn()
    {
        for (std::size_t sensor = 0; sensor < m_queues.size(); ++sensor)
        {
            StreamDescription& stream = m_group.streams[sensor];
            bool timed_out = false;
            const std::shared_ptr<dai::ImgFrame> frame = m_queues[sensor]->get<dai::ImgFrame>(FIRST_IMAGE, timed_out);
            if (timed_out || !frame)
            {
                throw CameraNotThere("the OAK camera '" + m_device->id() + "' sent no image of '" + stream.id +
                                     "' for " + std::to_string(FIRST_IMAGE.count()) + " seconds");
            }
            if (frame->getWidth() != stream.width || frame->getHeight() != stream.height)
            {
                throw CameraNotThere("the OAK camera '" + m_device->id() + "' sends '" + stream.id + "' at " +
                                     std::to_string(frame->getWidth()) + "x" + std::to_string(frame->getHeight()) +
                                     ", not the " + std::to_string(stream.width) + "x" + std::to_string(stream.height) +
                                     " it was asked for");
            }
            stream.intrinsics = intrinsics_of(*frame);
        }
    }

    const std::string& device_id() const
    {
        return m_device->id();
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
        if (m_imu_queue)
        {
            m_imu_thread = std::thread([this, &output] { measure(output); });
        }
    }

    bool lost() const override
    {
        return m_device->lost();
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

private:
    using Frames = std::vector<std::shared_ptr<dai::ImgFrame>>;

    void run(FrameOutput& output)
    {
        try
        {
            Frames frames(m_queues.size());
            std::vector<ImageInfo> images(m_queues.size());
            auto unpaired_logged = std::chrono::steady_clock::now();
            auto delivered = std::chrono::steady_clock::now();
            while (!m_stopping)
            {
                if (m_device->lost())
                {
                    return; // another camera of the device found out
                }
                if (m_device->device().isClosed())
                {
                    throw std::runtime_error("the device closed its connection");
                }
                if (!next_set(frames, delivered + m_silence))
                {
                    if (std::chrono::steady_clock::now() - delivered > m_silence)
                    {
                        throw std::runtime_error("the device sent no frame set for " +
                                                 std::to_string(m_silence.count()) + " milliseconds");
                    }
                    continue;
                }
                delivered = std::chrono::steady_clock::now();
                FrameTimeline timeline;
                timeline.sdk_ready_ns = ns_of(std::chrono::steady_clock::now());
                // The SDK gives the capture time on the host's monotonic clock.
                const std::int64_t capture_ns = ns_of(frames[0]->getTimestamp());
                if (capture_ns <= timeline.sdk_ready_ns && timeline.sdk_ready_ns - capture_ns < OLDEST_CAPTURE_NS)
                {
                    timeline.capture_ns = capture_ns;
                }
                if (write(output, frames, images))
                {
                    output.publish(images, timeline);
                }
                if (m_unpaired != 0 && std::chrono::steady_clock::now() - unpaired_logged > UNPAIRED_LOG_INTERVAL)
                {
                    m_logger->warn("camera '{}': dropped {} image(s) whose other eye did not come", m_id, m_unpaired);
                    m_unpaired = 0;
                    unpaired_logged = std::chrono::steady_clock::now();
                }
            }
        }
        catch (const std::exception& error)
        {
            // The device is gone, for every camera on it. The plugin goes on with its other
            // cameras, lets go of these and connects to the device again when it is back.
            m_logger->warn("camera '{}' stopped delivering frames: {}", m_id, error.what());
            m_device->mark_lost();
        }
    }

    // Hands over the samples of the inertial sensor as the device sends them. A sample is
    // the accelerometer's and the gyroscope's newest report at the gyroscope's time; the SDK
    // gives SI units and times on the host's monotonic clock.
    void measure(FrameOutput& output)
    {
        try
        {
            std::vector<ImuSample> samples;
            while (!m_stopping && !m_device->lost())
            {
                bool timed_out = false;
                const std::shared_ptr<dai::IMUData> data = m_imu_queue->get<dai::IMUData>(m_wait, timed_out);
                if (timed_out || !data)
                {
                    continue;
                }
                samples.clear();
                for (const dai::IMUPacket& packet : data->packets)
                {
                    ImuSample sample;
                    sample.time_ns = ns_of(packet.gyroscope.getTimestamp());
                    sample.device_time_ns = ns_of(packet.gyroscope.getTimestampDevice());
                    sample.acceleration = { packet.acceleroMeter.x, packet.acceleroMeter.y, packet.acceleroMeter.z };
                    sample.angular_velocity = { packet.gyroscope.x, packet.gyroscope.y, packet.gyroscope.z };
                    samples.push_back(sample);
                }
                output.add_imu(samples);
            }
        }
        catch (const std::exception& error)
        {
            m_logger->warn("camera '{}' stopped delivering inertial samples: {}", m_id, error.what());
            m_device->mark_lost();
        }
    }

    // One sensor's next image, or nothing when none came within the bound.
    std::shared_ptr<dai::ImgFrame> next(std::size_t sensor)
    {
        bool timed_out = false;
        std::shared_ptr<dai::ImgFrame> frame = m_queues[sensor]->get<dai::ImgFrame>(m_wait, timed_out);
        return timed_out ? nullptr : frame;
    }

    // The next images that were captured together: one of each sensor, with the same sequence
    // number, which is what the device gives the images of its synchronised sensors. An image
    // whose partner does not come, or came and went, is dropped and counted once the first
    // pair has shown that the sensors run. False when no set came within the bound, or by
    // `give_up`: when the device has been silent for as long as counts as a loss.
    bool next_set(Frames& frames, SteadyTime give_up)
    {
        for (std::size_t sensor = 0; sensor < frames.size(); ++sensor)
        {
            frames[sensor] = next(sensor);
        }
        const auto missing = [](const std::shared_ptr<dai::ImgFrame>& frame) { return frame == nullptr; };
        const auto older = [](const auto& a, const auto& b) { return a->getSequenceNum() < b->getSequenceNum(); };
        while (std::none_of(frames.begin(), frames.end(), missing))
        {
            const auto [oldest, newest] = std::minmax_element(frames.begin(), frames.end(), older);
            if ((*oldest)->getSequenceNum() == (*newest)->getSequenceNum())
            {
                m_paired = true;
                return true;
            }
            // Sensors whose numbers never meet would be replaced for ever: the search ends
            // when the camera is stopped, and at `give_up`.
            if (m_stopping || std::chrono::steady_clock::now() >= give_up)
            {
                break;
            }
            m_unpaired += m_paired ? 1 : 0;
            *oldest = next(static_cast<std::size_t>(oldest - frames.begin()));
        }
        if (m_paired)
        {
            m_unpaired +=
                static_cast<std::uint64_t>(frames.size() - std::count_if(frames.begin(), frames.end(), missing));
        }
        return false;
    }

    // Copies the images into free slots. False when the frame set is dropped: a stream has no
    // free slot, or an image is not what the camera was asked for.
    bool write(FrameOutput& output, const Frames& frames, std::vector<ImageInfo>& images)
    {
        for (std::size_t index = 0; index < frames.size(); ++index)
        {
            const dai::ImgFrame& frame = *frames[index];
            const std::optional<std::span<const std::byte>> pixels = pixels_of(frame, m_group.streams[index]);
            const std::optional<WritableImage> slot = pixels ? output.acquire(index) : std::nullopt;
            if (!slot)
            {
                for (std::size_t taken = 0; taken < index; ++taken)
                {
                    output.abandon(taken, images[taken].slot);
                }
                return false;
            }
            // The SDK owns the image it received, so the pixels are copied once: into the host
            // slot, or to the device, where the copy has finished when the call returns.
            if (m_on_gpu)
            {
                core::camera::copy_to_cuda(m_cuda_device, slot->cuda, *pixels);
            }
            else
            {
                std::memcpy(slot->data.data(), pixels->data(), pixels->size());
            }
            images[index] = {};
            images[index].slot = slot->slot;
            images[index].device_frame_id = static_cast<std::uint64_t>(frame.getSequenceNum());
            images[index].device_time_ns = ns_of(frame.getTimestampDevice());
        }
        return true;
    }

    // The image's planes as the stream describes them: one after another, rows end to end.
    // That is how the device sends them unless it pads its rows; then they are packed here.
    // Nothing when the image is not what the camera was asked for.
    std::optional<std::span<const std::byte>> pixels_of(const dai::ImgFrame& frame, const StreamDescription& stream)
    {
        const auto received = frame.getData();
        const std::span<const std::byte> data(reinterpret_cast<const std::byte*>(received.data()), received.size());
        const std::size_t stride = frame.getStride() != 0 ? frame.getStride() : frame.getWidth();
        const std::size_t plane_offsets[] = { frame.fb.p1Offset, frame.fb.p2Offset };
        bool as_asked = frame.getWidth() == stream.width && frame.getHeight() == stream.height && stride >= stream.width;
        bool is_packed = stride == stream.width;
        for (std::uint32_t plane = 0; as_asked && plane < stream.plane_count; ++plane)
        {
            const PlaneSize size = core::camera::plane_size_of(stream.pixel_format, stream.width, stream.height, plane);
            as_asked = plane_offsets[plane] + stride * (size.rows - 1) + size.row_bytes <= data.size();
            is_packed = is_packed && plane_offsets[plane] == stream.planes[plane].offset_bytes;
        }
        if (!as_asked)
        {
            if (!std::exchange(m_mismatch_logged, true))
            {
                m_logger->error(
                    "camera '{}' sends {}x{} images of {} bytes with rows of {} bytes, not the {}x{} it "
                    "was asked for",
                    m_id, frame.getWidth(), frame.getHeight(), data.size(), stride, stream.width, stream.height);
            }
            return std::nullopt;
        }
        if (is_packed)
        {
            return data.first(stream.slot_bytes);
        }
        m_packed.resize(stream.slot_bytes);
        for (std::uint32_t plane = 0; plane < stream.plane_count; ++plane)
        {
            const PlaneSize size = core::camera::plane_size_of(stream.pixel_format, stream.width, stream.height, plane);
            for (std::uint64_t row = 0; row < size.rows; ++row)
            {
                std::memcpy(m_packed.data() + stream.planes[plane].offset_bytes + row * size.row_bytes,
                            data.data() + plane_offsets[plane] + row * stride, size.row_bytes);
            }
        }
        return m_packed;
    }

    std::string m_id;
    std::shared_ptr<spdlog::logger> m_logger;
    bool m_on_gpu = false;
    core::camera::CudaDeviceUuid m_cuda_device = {};
    std::chrono::milliseconds m_wait{};
    std::chrono::milliseconds m_silence{}; // without a frame set for this long, the device counts as lost
    std::shared_ptr<OakDevice> m_device;
    std::vector<std::shared_ptr<dai::MessageQueue>> m_queues; // one per stream
    std::shared_ptr<dai::MessageQueue> m_imu_queue; // for the camera that publishes the inertial sensor
    GroupDescription m_group;
    std::vector<std::byte> m_packed; // an image whose rows the device padded, packed for the copy
    bool m_paired = false; // the sensors have delivered a first set
    std::uint64_t m_unpaired = 0; // images dropped for want of their partner, since the last log
    bool m_mismatch_logged = false;
    std::thread m_thread;
    std::thread m_imu_thread; // for the camera that publishes the inertial sensor
    std::atomic<bool> m_stopping{ false };
};

std::vector<OpenedCamera> open(std::span<const CameraConfig> cameras, DeviceIds& opened_on)
{
    // A device is connected to once, for all the cameras that are on it.
    Devices devices;
    std::vector<std::unique_ptr<OakSource>> sources;
    std::vector<OpenedCamera> opened;
    for (const CameraConfig& camera : cameras)
    {
        try
        {
            sources.push_back(std::make_unique<OakSource>(camera, devices, opened_on));
            opened.push_back({});
        }
        catch (const std::invalid_argument&)
        {
            throw; // an option the backend does not accept, which stops the plugin
        }
        catch (const std::exception& absent)
        {
            // The camera is not there: CameraNotThere, or what the SDK throws when the device
            // goes away while it is asked.
            sources.push_back(nullptr);
            opened.push_back({ nullptr, absent.what() });
        }
    }
    // The devices send from here on, each what all its cameras asked it for, and a camera
    // learns from its first images what its lenses are. A device that does not begin to send
    // is not there for any of its cameras.
    std::string not_sending;
    for (const std::shared_ptr<OakDevice>& device : devices.connected)
    {
        try
        {
            device->start();
        }
        catch (const std::exception& error)
        {
            device->mark_lost();
            not_sending = "the OAK camera '" + device->id() + "' did not begin to send: " + error.what();
        }
    }
    for (std::size_t i = 0; i < sources.size(); ++i)
    {
        if (!sources[i])
        {
            continue;
        }
        try
        {
            if (sources[i]->lost())
            {
                throw CameraNotThere(not_sending);
            }
            sources[i]->learn();
            opened_on[cameras[i].id] = sources[i]->device_id();
            opened[i].source = std::move(sources[i]);
        }
        catch (const std::exception& absent)
        {
            // Left out. Where another camera of its device runs, this one cannot join it
            // later: a device takes its cameras before it begins to send. Its next chance is
            // when the device is opened again, for all of them.
            opened[i].absent = absent.what();
        }
    }
    return opened;
}

// The devices that are plugged in and free, each named after its id.
std::vector<CameraConfig> discover()
{
    std::vector<CameraConfig> found;
    for (const dai::DeviceInfo& info : dai::Device::getAllAvailableDevices())
    {
        found.push_back({ "oak-" + info.getDeviceId(), BACKEND_NAME, { { "device", info.getDeviceId() } } });
    }
    return found;
}

} // namespace

Backend oak_backend()
{
    // When a device that went away is closed, the SDK waits for it to come back and connects
    // to it for a crash report, which holds the device for some ten seconds just when the
    // plugin wants it again. Turned off, unless whoever runs the plugin has set it.
    ::setenv("DEPTHAI_CRASHDUMP_TIMEOUT", "0", 0);
    const auto opened_on = std::make_shared<DeviceIds>();
    return { BACKEND_NAME, "Luxonis OAK cameras through DepthAI",
             [opened_on](std::span<const CameraConfig> cameras) { return open(cameras, *opened_on); }, discover };
}

} // namespace plugins::camera_oak
