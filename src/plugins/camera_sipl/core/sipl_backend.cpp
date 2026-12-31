// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_sipl/sipl_backend.hpp"

#include <camera/counter_clock.hpp>
#include <camera/dmabuf_pool.hpp>
#include <camera/options.hpp>
#include <camera/pair_matcher.hpp>
#include <log_bridge/logger.hpp>

#include <NvSIPLCamera.hpp>
#include <NvSIPLCameraQuery.hpp>
#include <NvSIPLClient.hpp>
#include <NvSIPLCommon.hpp>
#include <NvSIPLPipelineMgr.hpp>
#include <NvSIPLTrace.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <nvbufsurface.h>
#include <nvbufsurface_nvscibuf.h>
#include <nvscibuf.h>
#include <nvscisync.h>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace plugins::camera_sipl
{

using core::camera::Backend;
using core::camera::CameraConfig;
using core::camera::CameraSource;
using core::camera::CaptureMoment;
using core::camera::ColorMatrix;
using core::camera::ColorRange;
using core::camera::CounterClock;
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
using core::camera::UniqueFd;
using nvsipl::INvSIPLCamera;
using nvsipl::INvSIPLCameraQuery;
using nvsipl::INvSIPLClient;
using nvsipl::NVSIPL_STATUS_OK;
using nvsipl::SIPLStatus;

namespace
{

constexpr const char* BACKEND_NAME = "sipl";
constexpr auto ISP_OUTPUT = INvSIPLClient::ConsumerDesc::OutputType::ISP0;
constexpr auto RAW_OUTPUT = INvSIPLClient::ConsumerDesc::OutputType::ICP;

// The buffers SIPL needs in hand to keep capturing, on top of what readers hold. One was
// enough on an AGX Thor at 30 images per second; the second is for an image that is given
// back a little late.
constexpr std::uint32_t SIPL_RESERVE = 2;

// SIPL wants buffers for the sensor's raw image registered also when only the processed one
// is read: without them registering fails with a status that names nothing.
constexpr std::uint32_t RAW_BUFFERS = 6;

// How long one wait for an image is, so that a stop is noticed, and how long the image
// processor is given to finish an image it has handed over.
constexpr std::size_t IMAGE_WAIT_US = 100'000;
constexpr std::uint64_t COMPLETE_WAIT_US = 1'000'000;

// A camera that delivers no image for this long is gone, or for this many frames where that
// is longer. The first image is given longer.
constexpr std::chrono::seconds FIRST_IMAGE(10);
constexpr std::chrono::seconds SILENCE(1);
constexpr std::uint64_t SILENT_FRAMES = 4;

constexpr std::chrono::seconds LOG_INTERVAL(10);

// The frame set whose sensors' offset is logged: by then the sensors of a pair have fallen in
// with their trigger, which takes them a few frames after they start.
constexpr std::uint64_t SETTLED_FRAME_SETS = 30;

// A capture time further back than this is not one: the counter it was read from is then
// not the clock it is taken for.
constexpr std::int64_t OLDEST_CAPTURE_NS = 1'000'000'000;

constexpr const char* NOT_THERE = "are the cameras connected and powered, and is no other program using them?";

std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The cameras are not there to be opened; the plugin looks for them again.
class CameraNotThere : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

void must(SIPLStatus status, const std::string& what)
{
    if (status != NVSIPL_STATUS_OK)
    {
        throw CameraNotThere("SIPL: " + what + " failed (status " + std::to_string(static_cast<int>(status)) + ")");
    }
}

void must(NvSciError error, const std::string& what)
{
    if (error != NvSciError_Success)
    {
        throw CameraNotThere("NvSci: " + what + " failed (error " + std::to_string(static_cast<int>(error)) + ")");
    }
}

// SIPL names most failures only in what it prints itself, which is nothing unless it is
// asked. With the plugin's log at debug it is asked for its errors, and they go into the log.
void log_what_sipl_says(const char* message, int length)
{
    static const std::shared_ptr<spdlog::logger> logger = isaaccapture::Logger::get("isaaccapture.camera.Sipl");
    std::string_view text(message, length > 0 ? static_cast<std::size_t>(length) : 0);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\0'))
    {
        text.remove_suffix(1);
    }
    logger->debug("{}", text);
}

// A camera as its options name it.
struct Wanted
{
    std::string id;
    std::string platform_file; // SIPL's platform configuration file
    std::string configuration; // the configuration in it that the cameras are sensors of
    std::string tuning_directory; // where each module's tuning file is
    std::vector<std::uint32_t> sensors; // one, or the left and the right one of a pair
    DmabufLayout layout = DmabufLayout::ROWS;
};

/**
 * @brief What a camera's options ask for. SIPL is not needed for it, so an option the backend
 * does not accept is refused whether the cameras are there or not.
 * @throws std::invalid_argument for an option the backend does not accept.
 */
Wanted read_options(const CameraConfig& config)
{
    OptionReader options(config);
    Wanted wanted;
    wanted.id = config.id;
    wanted.platform_file = options.text("platform_config_json", "");
    wanted.configuration = options.text("platform_config_name", "");
    wanted.tuning_directory = options.text("nito_dir", "/var/nvidia/nvcam/settings/sipl");
    if (config.options.contains("left") || config.options.contains("right"))
    {
        if (config.options.contains("device") || !config.options.contains("left") || !config.options.contains("right"))
        {
            options.fail("a pair of sensors is named with 'left' and 'right', one sensor with 'device'");
        }
        wanted.sensors = { options.number("left", 0, 0, 63), options.number("right", 1, 0, 63) };
        if (wanted.sensors[0] == wanted.sensors[1])
        {
            options.fail("'left' and 'right' name the same sensor");
        }
    }
    else
    {
        wanted.sensors = { options.number("device", 0, 0, 63) };
    }
    const std::string layout = options.text("layout", "rows");
    options.finish();
    if (wanted.platform_file.empty() || wanted.configuration.empty())
    {
        options.fail(
            "SIPL needs 'platform_config_json', the board's platform configuration file, and "
            "'platform_config_name', the configuration in it");
    }
    if (layout != "rows" && layout != "blocks")
    {
        options.fail("option 'layout' is '" + layout + "'; it takes rows or blocks");
    }
    wanted.layout = layout == "blocks" ? DmabufLayout::BLOCKS : DmabufLayout::ROWS;
    return wanted;
}

// One sensor of the configuration.
struct SensorInfo
{
    std::uint32_t id = 0; // its pipeline index: the sensor's place in the configuration
    std::string module; // the camera module's name, which is also its tuning file's
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    double fps = 0.0;
    std::size_t transport = 0; // which of the configuration's deserializers it is on
    std::optional<std::uint32_t> link; // its link on that deserializer; none for a sensor that is not on one
};

// The sensors of a configuration: module -> sensor configurations.
std::vector<SensorInfo> sensors_of(const nvsipl::sensorconfig::SensorSystemConfig& config)
{
    std::vector<SensorInfo> found;
    for (const auto& module : config.modules)
    {
        std::size_t transport = 0;
        while (transport < config.transports.size() && config.transports[transport].transportId != module.transportId)
        {
            ++transport;
        }
        std::visit(
            [&](const auto& kind)
            {
                for (const auto& variant : kind.sensorConfigs)
                {
                    std::visit(
                        [&](const auto& sensor)
                        {
                            SensorInfo info;
                            info.id = sensor.id;
                            info.module = module.name;
                            info.transport = transport;
                            if constexpr (requires { kind.linkIndex; })
                            {
                                info.link = kind.linkIndex;
                            }
                            if (!sensor.vcInfoList.empty())
                            {
                                const auto& channel = sensor.vcInfoList.front();
                                info.width = channel.resolution.width;
                                info.height = channel.resolution.height;
                                info.fps = static_cast<double>(channel.fps);
                            }
                            found.push_back(std::move(info));
                        },
                        variant);
                }
            },
            module.moduleType);
    }
    return found;
}

std::string listed(const std::vector<SensorInfo>& sensors)
{
    std::string text;
    for (const SensorInfo& sensor : sensors)
    {
        text += (text.empty() ? "" : ", ") + std::to_string(sensor.id) + " (" + sensor.module + ", " +
                std::to_string(sensor.width) + "x" + std::to_string(sensor.height) + ")";
    }
    return text.empty() ? "none" : text;
}

// One image buffer: SIPL's handle on it, and the board's view of it, whose descriptor is
// what readers are sent.
struct Buffer
{
    NvSciBufObj object = nullptr;
    NvBufSurface* surface = nullptr;
};

// The buffers of one sensor. SIPL fills only buffers that were allocated for it through
// NvSci, so they are the camera's own and not the camera library's.
struct SensorBuffers
{
    NvSciBufAttrList attributes = nullptr; // what an image buffer of this sensor is allocated from
    std::vector<Buffer> images; // by slot
    NvSciBufAttrList raw_attributes = nullptr;
    std::vector<NvSciBufObj> raw; // never read
};

// What outlives the cameras being opened and lost: the buffers. Readers keep reading them
// while a lost camera is away, so the camera that comes back captures into the same ones.
struct Kept
{
    NvSciBufModule buffers = nullptr;
    NvSciSyncModule syncs = nullptr;
    std::map<std::uint32_t, SensorBuffers> sensors; // by pipeline index

    Kept() = default;
    Kept(const Kept&) = delete;
    Kept& operator=(const Kept&) = delete;

    ~Kept()
    {
        for (auto& [id, sensor] : sensors)
        {
            for (const Buffer& buffer : sensor.images)
            {
                NvBufSurfaceDestroy(buffer.surface);
                NvSciBufObjFree(buffer.object);
            }
            for (const NvSciBufObj object : sensor.raw)
            {
                NvSciBufObjFree(object);
            }
            if (sensor.attributes != nullptr)
            {
                NvSciBufAttrListFree(sensor.attributes);
            }
            if (sensor.raw_attributes != nullptr)
            {
                NvSciBufAttrListFree(sensor.raw_attributes);
            }
        }
        if (syncs != nullptr)
        {
            NvSciSyncModuleClose(syncs);
        }
        if (buffers != nullptr)
        {
            NvSciBufModuleClose(buffers);
        }
    }

    void open_modules()
    {
        if (buffers == nullptr)
        {
            must(NvSciBufModuleOpen(&buffers), "opening the buffer module");
        }
        if (syncs == nullptr)
        {
            must(NvSciSyncModuleOpen(&syncs), "opening the sync module");
        }
    }

    // One more image buffer of a sensor, with the board's view of it.
    void add_image(SensorBuffers& sensor)
    {
        Buffer buffer;
        must(NvSciBufObjAlloc(sensor.attributes, &buffer.object), "allocating an image buffer");
        if (NvmmNvSciBufToNvBufSurface(buffer.object, &buffer.surface) != 0 || buffer.surface == nullptr)
        {
            NvSciBufObjFree(buffer.object);
            throw CameraNotThere("the board gives no view of an image buffer of SIPL's");
        }
        buffer.surface->numFilled = 1; // the board's encoder refuses a surface that says it is empty
        sensor.images.push_back(buffer);
    }
};

// What SIPL handed over goes back to it, unless the camera has taken it to keep.
struct GiveBack
{
    void operator()(INvSIPLClient::INvSIPLBuffer* buffer) const
    {
        buffer->Release();
    }
};
using HandedOver = std::unique_ptr<INvSIPLClient::INvSIPLBuffer, GiveBack>;

// An image SIPL handed over, complete.
struct Image
{
    std::uint32_t slot = 0;
    std::uint64_t frame_number = 0;
    std::uint64_t start_of_frame_ns = 0; // on the board's counter; 0 when SIPL does not say
    std::int64_t ready_ns = 0; // when it was complete, on the host's clock
};

// A camera's sensor as the camera joins: the slots SIPL may write into, and where its images go.
struct Joining
{
    std::uint32_t sensor = 0;
    std::vector<std::uint32_t> free_slots;
    std::function<void(const Image&)> deliver;
};

/**
 * @brief What SIPL has open for the plugin. Every camera's sensors are pipelines of one SIPL
 * camera object, which is brought up, started and stopped as a whole: so the plugin's cameras
 * are opened together, capture once the last of them has started, and are lost together.
 */
class SiplRig
{
public:
    /**
     * @throws std::invalid_argument for what is wrong with the configuration as written.
     * @throws CameraNotThere when SIPL cannot bring the cameras up.
     */
    SiplRig(std::shared_ptr<Kept> kept, const std::vector<Wanted>& cameras)
        : m_kept(std::move(kept)),
          m_platform_file(cameras.front().platform_file),
          m_configuration(cameras.front().configuration),
          m_layout(cameras.front().layout),
          m_logger(isaaccapture::Logger::get("isaaccapture.camera.SiplRig"))
    {
        for (const Wanted& camera : cameras)
        {
            for (const std::uint32_t sensor : camera.sensors)
            {
                m_pipelines.push_back(std::make_unique<Pipeline>());
                m_pipelines.back()->info.id = sensor;
            }
        }
        if (nvsipl::INvSIPLTrace* const trace = nvsipl::INvSIPLTrace::GetInstance(); trace != nullptr)
        {
            trace->SetLevel(nvsipl::INvSIPLTrace::LevelError);
            trace->SetHook(&log_what_sipl_says, false);
        }
        read_configuration(cameras.front().tuning_directory);
        // The platform file says the rates, so this too is refused whether the cameras are there or not.
        for (const Wanted& camera : cameras)
        {
            if (camera.sensors.size() == 2 && sensor(camera.sensors[0]).fps != sensor(camera.sensors[1]).fps)
            {
                throw std::invalid_argument("camera '" + camera.id +
                                            "': the sensors of the pair do not capture at the "
                                            "same rate in the platform file");
            }
        }
        bring_up();
    }

    ~SiplRig()
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        shut_down();
    }

    SiplRig(const SiplRig&) = delete;
    SiplRig& operator=(const SiplRig&) = delete;

    const SensorInfo& sensor(std::uint32_t id) const
    {
        return pipeline_of(id).info;
    }

    // The descriptor of a sensor's first buffer, which its stream is described from.
    int first_buffer(std::uint32_t id) const
    {
        return static_cast<int>(m_kept->sensors.at(id).images.front().surface->surfaceList[0].bufferDesc);
    }

    // A copy of each buffer's descriptor, for `count` buffers of a sensor: the ones it has,
    // and as many more as are missing.
    std::vector<UniqueFd> buffers_of(std::uint32_t id, std::uint32_t count)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        if (m_capturing)
        {
            throw std::logic_error("a SIPL camera's buffers are asked for while it captures");
        }
        SensorBuffers& buffers = m_kept->sensors.at(id);
        while (buffers.images.size() < count)
        {
            m_kept->add_image(buffers);
        }
        std::vector<UniqueFd> copies;
        for (std::uint32_t slot = 0; slot < count; ++slot)
        {
            const int own = static_cast<int>(buffers.images[slot].surface->surfaceList[0].bufferDesc);
            copies.emplace_back(::fcntl(own, F_DUPFD_CLOEXEC, 0));
            if (!copies.back().valid())
            {
                throw std::runtime_error("a buffer's descriptor cannot be copied");
            }
        }
        return copies;
    }

    /**
     * @brief A camera is ready to capture. SIPL starts once every camera has said so: its
     * buffers have to be registered before it starts, all sensors' at once. What goes wrong
     * then is a lost camera, not an exception: the plugin opens the cameras again.
     */
    void join(std::vector<Joining> joining)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        for (Joining& joined : joining)
        {
            Pipeline& pipeline = pipeline_of(joined.sensor);
            pipeline.registered = std::move(joined.free_slots);
            pipeline.deliver = std::move(joined.deliver);
            pipeline.joined = true;
        }
        if (m_capturing || m_lost ||
            !std::ranges::all_of(m_pipelines, [](const auto& pipeline) { return pipeline->joined; }))
        {
            return;
        }
        try
        {
            if (!m_camera)
            {
                bring_up(); // the cameras were stopped and are started again
            }
            start_capture();
        }
        catch (const std::exception& error)
        {
            fail(error.what());
        }
    }

    // A camera stops, and with it all of them: SIPL stops as a whole.
    void leave()
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        shut_down();
        for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
        {
            pipeline->joined = false;
            pipeline->deliver = nullptr;
        }
    }

    // Gives a buffer back to SIPL to capture into: one whose image no reader holds any more,
    // or one whose image is not published. Nothing happens for a buffer SIPL has.
    void give_back(std::uint32_t sensor, std::uint32_t slot)
    {
        const std::lock_guard<std::mutex> lock(m_images_mutex);
        Pipeline& pipeline = pipeline_of(sensor);
        if (slot < pipeline.with_camera.size() && pipeline.with_camera[slot] != nullptr)
        {
            pipeline.with_camera[slot]->Release();
            pipeline.with_camera[slot] = nullptr;
        }
    }

    // The cameras are gone: said once, by whichever thread finds out first.
    void fail(const std::string& reason)
    {
        if (!m_lost.exchange(true))
        {
            m_logger->error("the SIPL cameras stopped delivering: {}", reason);
        }
        m_stopping = true;
    }

    bool lost() const
    {
        return m_lost;
    }

    // The frames SIPL dropped since this was last asked.
    std::uint64_t take_dropped()
    {
        return m_dropped_by_sipl.exchange(0);
    }

private:
    // One sensor: a pipeline of SIPL, and a stream of a camera.
    struct Pipeline
    {
        SensorInfo info;
        std::vector<std::uint8_t> tuning; // the module's tuning file
        nvsipl::NvSIPLPipelineQueues queues{};
        NvSciSyncObj sync = nullptr;
        NvSciSyncCpuWaitContext wait_context = nullptr;

        bool joined = false; // its camera is ready to capture
        std::vector<std::uint32_t> registered; // the slots SIPL writes into until it is stopped
        std::function<void(const Image&)> deliver;
        // By slot: the image SIPL handed over and has not got back; null while SIPL has the buffer.
        std::vector<INvSIPLClient::INvSIPLBuffer*> with_camera;
        // Its thread only: what the sensor last reported, when that was last said, and the
        // notifications that were said once.
        std::optional<std::pair<double, double>> exposure; // seconds, gain
        std::chrono::steady_clock::time_point exposure_logged;
        std::set<int> notifications_said;
        std::thread thread;
    };

    Pipeline& pipeline_of(std::uint32_t sensor) const
    {
        for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
        {
            if (pipeline->info.id == sensor)
            {
                return *pipeline;
            }
        }
        throw std::logic_error("sensor " + std::to_string(sensor) + " is not a sensor of the plugin's cameras");
    }

    // What the platform file says of the sensors, and each module's tuning file: files only, so
    // what is wrong here is wrong with the configuration as written.
    void read_configuration(const std::string& tuning_directory)
    {
        const auto refuse = [this](SIPLStatus status, const std::string& what)
        {
            if (status != NVSIPL_STATUS_OK)
            {
                throw std::invalid_argument("SIPL does not " + what + " (status " +
                                            std::to_string(static_cast<int>(status)) + "); the platform file is '" +
                                            m_platform_file + "'");
            }
        };
        std::unique_ptr<INvSIPLCameraQuery> query = INvSIPLCameraQuery::GetInstance();
        if (!query)
        {
            throw CameraNotThere("SIPL gives no query interface");
        }
        refuse(query->ParseDatabase(), "read its drivers' database");
        refuse(query->ParseJsonFile(m_platform_file), "read the platform file");
        nvsipl::sensorconfig::SensorSystemConfig config;
        refuse(query->GetSensorSystemConfig(m_configuration, config),
               "find the configuration '" + m_configuration + "' in the platform file");
        const std::vector<SensorInfo> all = sensors_of(config);
        m_masks.assign(config.transports.size(), 0);
        for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
        {
            const auto found =
                std::ranges::find_if(all, [&](const SensorInfo& info) { return info.id == pipeline->info.id; });
            if (found == all.end())
            {
                throw std::invalid_argument("the configuration '" + m_configuration + "' has no sensor " +
                                            std::to_string(pipeline->info.id) + "; it has " + listed(all));
            }
            if (!found->link || *found->link > 3 || found->transport >= m_masks.size())
            {
                throw std::invalid_argument("sensor " + std::to_string(found->id) + " of '" + m_configuration +
                                            "' is not on a deserializer's link, which is how this plugin "
                                            "tells SIPL which sensors to open");
            }
            pipeline->info = *found;
            // A deserializer's mask has a hexadecimal digit for each of its four links.
            m_masks[found->transport] |= 1u << (4 * *found->link);

            const std::string path = tuning_directory + "/" + found->module + ".nito";
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file)
            {
                throw std::invalid_argument("the tuning file '" + path + "' of camera module '" + found->module +
                                            "' cannot be read; the image processor has no tuning without it");
            }
            const std::streamoff size = file.tellg();
            pipeline->tuning.resize(size > 0 ? static_cast<std::size_t>(size) : 0);
            file.seekg(0);
            if (size <= 0 || !file.read(reinterpret_cast<char*>(pipeline->tuning.data()), size))
            {
                throw std::invalid_argument("the tuning file '" + path + "' cannot be read in full");
            }
        }
    }

    // Brings SIPL up to where the cameras are initialised and their buffers can be registered.
    // What describes a pipeline comes before Init(), what binds a resource to it after. With
    // m_mutex held, or from the constructor.
    void bring_up()
    {
        m_kept->open_modules();
        try
        {
            m_query = INvSIPLCameraQuery::GetInstance();
            if (!m_query)
            {
                throw CameraNotThere("SIPL gives no query interface");
            }
            must(m_query->ParseDatabase(), "reading the drivers' database");
            must(m_query->ParseJsonFile(m_platform_file), "reading the platform file");
            m_system = std::make_unique<nvsipl::sensorconfig::SensorSystemConfig>();
            must(m_query->GetSensorSystemConfig(m_configuration, *m_system), "finding the configuration");
            must(m_query->ApplyMask(*m_system, m_masks), "choosing the sensors");
            // The masks are worked out from the sensors' indices as the whole configuration has
            // them; the sensors that are left have to be those, under the same indices.
            const std::vector<SensorInfo> left = sensors_of(*m_system);
            for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
            {
                if (std::ranges::none_of(left, [&](const SensorInfo& info) { return info.id == pipeline->info.id; }))
                {
                    throw std::invalid_argument("SIPL's link masks leave the sensors " + listed(left) + " of '" +
                                                m_configuration + "', and sensor " + std::to_string(pipeline->info.id) +
                                                " is not among them");
                }
            }
            m_camera = INvSIPLCamera::GetInstance();
            if (!m_camera)
            {
                throw CameraNotThere("SIPL gives no camera interface");
            }
            must(m_camera->SetPlatformCfg(*m_system), "taking the platform configuration");
            for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
            {
                nvsipl::NvSIPLPipelineConfiguration wanted{};
                // The processed image only: the raw one is not read.
                wanted.captureOutputRequested = false;
                wanted.isp0OutputRequested = true;
                // Slices stay on, as SIPL has them by default: the image processor then works
                // while the frame still arrives, and has the image about 3 ms sooner than when
                // it starts at the frame's end. The slice count is left to SIPL.
                wanted.bufferCfg.maxIsp0BufferCount = core::camera::MAX_SLOTS_PER_STREAM;
                pipeline->queues = {};
                must(m_camera->SetPipelineCfg(pipeline->info.id, wanted, pipeline->queues),
                     "configuring sensor " + std::to_string(pipeline->info.id));
            }
            for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
            {
                describe_buffers(*pipeline);
                make_sync(*pipeline);
            }
            const SIPLStatus status = m_camera->Init();
            if (status != NVSIPL_STATUS_OK)
            {
                throw CameraNotThere("SIPL could not bring the cameras up (status " +
                                     std::to_string(static_cast<int>(status)) + "): " + NOT_THERE);
            }
            m_initialised = true;
        }
        catch (...)
        {
            shut_down();
            throw;
        }
    }

    // Asks the image processor what a sensor's buffers have to be, and makes the first one of
    // a sensor that has none yet: its stream is described from it.
    void describe_buffers(Pipeline& pipeline)
    {
        const std::uint32_t id = pipeline.info.id;
        SensorBuffers& buffers = m_kept->sensors[id];

        NvSciBufAttrList raw = nullptr;
        must(NvSciBufAttrListCreate(m_kept->buffers, &raw), "making an attribute list");
        NvSciBufType type = NvSciBufType_Image;
        NvSciBufAttrValAccessPerm access = NvSciBufAccessPerm_ReadWrite;
        NvSciBufAttrKeyValuePair raw_pairs[] = {
            { NvSciBufGeneralAttrKey_Types, &type, sizeof(type) },
            { NvSciBufGeneralAttrKey_RequiredPerm, &access, sizeof(access) },
        };
        NvSciError error = NvSciBufAttrListSetAttrs(raw, raw_pairs, std::size(raw_pairs));
        SIPLStatus status = error == NvSciError_Success ? m_camera->GetImageAttributes(id, RAW_OUTPUT, raw) :
                                                          nvsipl::NVSIPL_STATUS_ERROR;
        if (status == NVSIPL_STATUS_OK && buffers.raw_attributes == nullptr)
        {
            NvSciBufAttrList lists[] = { raw };
            NvSciBufAttrList conflict = nullptr;
            error = NvSciBufAttrListReconcile(lists, 1U, &buffers.raw_attributes, &conflict);
            if (conflict != nullptr)
            {
                NvSciBufAttrListFree(conflict);
            }
        }
        NvSciBufAttrListFree(raw);
        must(error, "describing sensor " + std::to_string(id) + "'s raw image");
        must(status, "asking for sensor " + std::to_string(id) + "'s raw image");
        while (buffers.raw.size() < RAW_BUFFERS)
        {
            NvSciBufObj object = nullptr;
            must(NvSciBufObjAlloc(buffers.raw_attributes, &object), "allocating a raw image buffer");
            buffers.raw.push_back(object);
        }

        // The processed image: luma and chroma, 8 bits, BT.709 in full range, which is what
        // the image processor makes, in rows or in blocks.
        NvSciBufAttrList asked = nullptr;
        must(NvSciBufAttrListCreate(m_kept->buffers, &asked), "making an attribute list");
        // CPU access has to be asked for: the board's own attribute list below asks for it,
        // and SIPL refuses buffers whose two lists disagree.
        bool cpu = true;
        bool cache = true;
        NvSciBufAttrValImageLayoutType layout =
            m_layout == DmabufLayout::BLOCKS ? NvSciBufImage_BlockLinearType : NvSciBufImage_PitchLinearType;
        NvSciBufSurfType surface = NvSciSurfType_YUV;
        NvSciBufSurfMemLayout memory = NvSciSurfMemLayout_SemiPlanar;
        NvSciBufSurfSampleType sampling = NvSciSurfSampleType_420;
        NvSciBufSurfBPC depth = NvSciSurfBPC_8;
        NvSciBufSurfComponentOrder order = NvSciSurfComponentOrder_YUV;
        NvSciBufAttrValColorStd colour[] = { NvSciColorStd_REC709_ER };
        NvSciBufAttrKeyValuePair pairs[] = {
            { NvSciBufGeneralAttrKey_Types, &type, sizeof(type) },
            { NvSciBufGeneralAttrKey_RequiredPerm, &access, sizeof(access) },
            { NvSciBufGeneralAttrKey_NeedCpuAccess, &cpu, sizeof(cpu) },
            { NvSciBufGeneralAttrKey_EnableCpuCache, &cache, sizeof(cache) },
            { NvSciBufImageAttrKey_Layout, &layout, sizeof(layout) },
            { NvSciBufImageAttrKey_SurfType, &surface, sizeof(surface) },
            { NvSciBufImageAttrKey_SurfMemLayout, &memory, sizeof(memory) },
            { NvSciBufImageAttrKey_SurfSampleType, &sampling, sizeof(sampling) },
            { NvSciBufImageAttrKey_SurfBPC, &depth, sizeof(depth) },
            { NvSciBufImageAttrKey_SurfComponentOrder, &order, sizeof(order) },
            { NvSciBufImageAttrKey_SurfColorStd, &colour, sizeof(colour) },
        };
        error = NvSciBufAttrListSetAttrs(asked, pairs, std::size(pairs));
        status = error == NvSciError_Success ? m_camera->GetImageAttributes(id, ISP_OUTPUT, asked) :
                                               nvsipl::NVSIPL_STATUS_ERROR;
        if (error == NvSciError_Success && status != NVSIPL_STATUS_OK)
        {
            // Asked before the cameras are touched, so it is the board that has no such image,
            // and looking again does not change that.
            NvSciBufAttrListFree(asked);
            throw std::invalid_argument(
                "the image processor gives sensor " + std::to_string(id) + " no image in " +
                (m_layout == DmabufLayout::BLOCKS ? "blocks" : "rows") + " (status " +
                std::to_string(static_cast<int>(status)) + ")" +
                (m_layout == DmabufLayout::BLOCKS ? "" : "; on a board that has none in rows, set 'layout' to blocks"));
        }
        if (status == NVSIPL_STATUS_OK)
        {
            // The image's size is the image processor's to say, and its colour is what the
            // streams are described with.
            NvSciBufAttrKeyValuePair said[] = {
                { NvSciBufImageAttrKey_SurfWidthBase, nullptr, 0 },
                { NvSciBufImageAttrKey_SurfHeightBase, nullptr, 0 },
                { NvSciBufImageAttrKey_SurfColorStd, nullptr, 0 },
            };
            if (NvSciBufAttrListGetAttrs(asked, said, std::size(said)) == NvSciError_Success)
            {
                if (said[0].value != nullptr && said[1].value != nullptr)
                {
                    pipeline.info.width = *static_cast<const std::uint32_t*>(said[0].value);
                    pipeline.info.height = *static_cast<const std::uint32_t*>(said[1].value);
                }
                if (said[2].value != nullptr &&
                    *static_cast<const NvSciBufAttrValColorStd*>(said[2].value) != NvSciColorStd_REC709_ER)
                {
                    NvSciBufAttrListFree(asked);
                    throw CameraNotThere("the image processor makes sensor " + std::to_string(id) +
                                         "'s image in another colour standard than BT.709 in full range");
                }
            }
        }
        if (status == NVSIPL_STATUS_OK && buffers.attributes == nullptr)
        {
            // The board's view of the buffer is described before the buffer is allocated,
            // or SIPL does not take the buffer.
            NvmmImageParams view{};
            view.width = pipeline.info.width;
            view.height = pipeline.info.height;
            view.colorFormat = NVBUF_COLOR_FORMAT_NV12_709_ER;
            view.layout = m_layout == DmabufLayout::BLOCKS ? NVBUF_LAYOUT_BLOCK_LINEAR : NVBUF_LAYOUT_PITCH;
            view.displayscanformat = NVBUF_DISPLAYSCANFORMAT_PROGRESSIVE;
            NvSciBufAttrList board = nullptr;
            error = NvSciBufAttrListCreate(m_kept->buffers, &board);
            if (error == NvSciError_Success)
            {
                NvSciBufAttrList lists[] = { asked, board };
                NvSciBufAttrList conflict = nullptr;
                error = NvmmImageFillNvSciBufAttrList(&view, board) == 0 ?
                            NvSciBufAttrListReconcile(lists, 2U, &buffers.attributes, &conflict) :
                            NvSciError_BadParameter;
                if (conflict != nullptr)
                {
                    NvSciBufAttrListFree(conflict);
                }
                NvSciBufAttrListFree(board);
            }
        }
        NvSciBufAttrListFree(asked);
        must(error, "describing sensor " + std::to_string(id) + "'s image");
        if (buffers.images.empty())
        {
            m_kept->add_image(buffers);
        }
    }

    // The image processor says through this when it has finished writing an image.
    void make_sync(Pipeline& pipeline)
    {
        must(NvSciSyncCpuWaitContextAlloc(m_kept->syncs, &pipeline.wait_context), "making a wait context");
        NvSciSyncAttrList signaler = nullptr;
        NvSciSyncAttrList waiter = nullptr;
        NvSciSyncAttrList reconciled = nullptr;
        NvSciSyncAttrList conflict = nullptr;
        must(NvSciSyncAttrListCreate(m_kept->syncs, &signaler), "making a sync attribute list");
        NvSciError error = NvSciSyncAttrListCreate(m_kept->syncs, &waiter);
        SIPLStatus status = NVSIPL_STATUS_OK;
        if (error == NvSciError_Success)
        {
            NvSciSyncAccessPerm access = NvSciSyncAccessPerm_WaitOnly;
            bool cpu = true;
            NvSciSyncAttrKeyValuePair pairs[] = {
                { NvSciSyncAttrKey_NeedCpuAccess, &cpu, sizeof(cpu) },
                { NvSciSyncAttrKey_RequiredPerm, &access, sizeof(access) },
            };
            error = NvSciSyncAttrListSetAttrs(waiter, pairs, std::size(pairs));
        }
        if (error == NvSciError_Success)
        {
            status = m_camera->FillNvSciSyncAttrList(pipeline.info.id, ISP_OUTPUT, signaler, nvsipl::SIPL_SIGNALER);
        }
        if (error == NvSciError_Success && status == NVSIPL_STATUS_OK)
        {
            NvSciSyncAttrList lists[] = { signaler, waiter };
            error = NvSciSyncAttrListReconcile(lists, 2U, &reconciled, &conflict);
        }
        if (error == NvSciError_Success && status == NVSIPL_STATUS_OK)
        {
            error = NvSciSyncObjAlloc(reconciled, &pipeline.sync);
        }
        for (const NvSciSyncAttrList list : { signaler, waiter, reconciled, conflict })
        {
            if (list != nullptr)
            {
                NvSciSyncAttrListFree(list);
            }
        }
        must(error, "making sensor " + std::to_string(pipeline.info.id) + "'s sync object");
        must(status, "asking for sensor " + std::to_string(pipeline.info.id) + "'s sync attributes");
    }

    // Registers the buffers, starts a thread for each sensor and starts SIPL. Called with
    // m_mutex held, once every camera has joined.
    void start_capture()
    {
        for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
        {
            const std::uint32_t id = pipeline->info.id;
            const SensorBuffers& buffers = m_kept->sensors.at(id);
            // Only what is free: a buffer a reader still holds from before the cameras were
            // lost stays out, since SIPL writes into every buffer it is given.
            std::vector<NvSciBufObj> images;
            for (const std::uint32_t slot : pipeline->registered)
            {
                images.push_back(buffers.images.at(slot).object);
            }
            if (images.size() <= SIPL_RESERVE)
            {
                throw CameraNotThere("sensor " + std::to_string(id) + " has " + std::to_string(images.size()) +
                                     " free buffer(s) and SIPL needs more than " + std::to_string(SIPL_RESERVE) +
                                     ": readers hold the others");
            }
            {
                const std::lock_guard<std::mutex> lock(m_images_mutex);
                pipeline->with_camera.assign(buffers.images.size(), nullptr);
            }
            must(m_camera->RegisterImages(id, RAW_OUTPUT, buffers.raw), "registering the raw image buffers");
            must(m_camera->RegisterImages(id, ISP_OUTPUT, images), "registering the image buffers");
            must(m_camera->RegisterNvSciSyncObj(id, ISP_OUTPUT, nvsipl::NVSIPL_EOFSYNCOBJ, pipeline->sync),
                 "registering the sync object");
            nvsipl::ISiplControlAuto* control = nullptr;
            must(m_camera->RegisterAutoControlPlugin(id, nvsipl::NV_PLUGIN, control, pipeline->tuning),
                 "registering the tuning of module '" + pipeline->info.module + "'");
        }
        m_stopping = false;
        m_capturing = true;
        // The threads are there before SIPL starts: the first images come before Start() returns.
        for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
        {
            Pipeline* const raw = pipeline.get();
            raw->thread = std::thread([this, raw] { capture(*raw); });
        }
        m_started = true; // also when it fails part of the way: SIPL is then stopped
        const SIPLStatus status = m_camera->Start();
        if (status != NVSIPL_STATUS_OK)
        {
            throw CameraNotThere("SIPL could not start the cameras (status " +
                                 std::to_string(static_cast<int>(status)) + "): " + NOT_THERE);
        }
        m_logger->info("SIPL captures {} sensor(s) of '{}'", m_pipelines.size(), m_configuration);
    }

    // Ends what SIPL has open. The buffers stay. With m_mutex held, which the sensors' threads
    // never take.
    void shut_down()
    {
        m_stopping = true;
        for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
        {
            if (pipeline->thread.joinable())
            {
                pipeline->thread.join();
            }
        }
        m_capturing = false;
        // SIPL stops before it gets its images back: it writes into a buffer from the moment
        // it has it again, and a reader may still hold the image that is in it.
        if (m_camera && std::exchange(m_started, false))
        {
            m_camera->Stop();
        }
        {
            // A reader that still holds one goes on reading the buffer, which nothing writes
            // any more.
            const std::lock_guard<std::mutex> images(m_images_mutex);
            for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
            {
                for (INvSIPLClient::INvSIPLBuffer*& image : pipeline->with_camera)
                {
                    if (image != nullptr)
                    {
                        image->Release();
                        image = nullptr;
                    }
                }
            }
        }
        if (m_camera)
        {
            if (std::exchange(m_initialised, false))
            {
                m_camera->Deinit();
            }
            m_camera.reset();
        }
        m_system.reset();
        m_query.reset();
        for (const std::unique_ptr<Pipeline>& pipeline : m_pipelines)
        {
            if (pipeline->sync != nullptr)
            {
                NvSciSyncObjFree(pipeline->sync);
                pipeline->sync = nullptr;
            }
            if (pipeline->wait_context != nullptr)
            {
                NvSciSyncCpuWaitContextFree(pipeline->wait_context);
                pipeline->wait_context = nullptr;
            }
        }
    }

    // One sensor's thread: takes each image SIPL has filled and passes it on.
    void capture(Pipeline& pipeline)
    {
        try
        {
            if (pipeline.queues.isp0CompletionQueue == nullptr)
            {
                throw std::runtime_error("SIPL gave no queue for its images");
            }
            auto delivered = std::chrono::steady_clock::now();
            const std::chrono::nanoseconds silence = std::max<std::chrono::nanoseconds>(
                SILENCE, std::chrono::nanoseconds(
                             static_cast<std::int64_t>(SILENT_FRAMES * 1e9 / std::max(pipeline.info.fps, 1.0))));
            std::chrono::nanoseconds patience = std::max<std::chrono::nanoseconds>(FIRST_IMAGE, silence);
            std::uint64_t handed_over = 0;
            while (!m_stopping)
            {
                // Before an image is taken: a failure that is told here ends the loop.
                read_notifications(pipeline);
                INvSIPLClient::INvSIPLBuffer* taken = nullptr;
                const SIPLStatus status = pipeline.queues.isp0CompletionQueue->Get(taken, IMAGE_WAIT_US);
                HandedOver buffer(taken);
                if (status == nvsipl::NVSIPL_STATUS_EOF)
                {
                    if (m_stopping)
                    {
                        break; // the queue ends when SIPL is stopped
                    }
                    throw std::runtime_error("SIPL ended its queue of images");
                }
                if (status != NVSIPL_STATUS_OK && status != nvsipl::NVSIPL_STATUS_TIMED_OUT)
                {
                    throw std::runtime_error("SIPL hands over no image (status " +
                                             std::to_string(static_cast<int>(status)) + ")");
                }
                if (!buffer)
                {
                    if (std::chrono::steady_clock::now() - delivered > patience)
                    {
                        throw std::runtime_error(
                            "it delivered no image for " +
                            std::to_string(std::chrono::duration_cast<std::chrono::seconds>(patience).count()) +
                            " seconds");
                    }
                    continue;
                }
                // What counts is an image: SIPL also hands over a buffer for a frame it dropped.
                if (const std::optional<Image> image = complete(pipeline, std::move(buffer), ++handed_over))
                {
                    delivered = std::chrono::steady_clock::now();
                    patience = silence;
                    pipeline.deliver(*image);
                    // After the image has gone out, never before: a log line is a write. What
                    // the auto-exposure settled on does not show in the frame rate, and an image
                    // that is too dark or too bright is its doing.
                    if (pipeline.exposure && delivered - pipeline.exposure_logged > LOG_INTERVAL)
                    {
                        pipeline.exposure_logged = delivered;
                        m_logger->debug("sensor {}: exposure {:.3f} ms, gain {:.2f}", pipeline.info.id,
                                        pipeline.exposure->first * 1e3, pipeline.exposure->second);
                    }
                }
                else if (std::chrono::steady_clock::now() - delivered > patience)
                {
                    throw std::runtime_error(
                        "it delivered only dropped frames for " +
                        std::to_string(std::chrono::duration_cast<std::chrono::seconds>(patience).count()) + " seconds");
                }
            }
        }
        catch (const std::exception& error)
        {
            // The cameras are reported lost, and the plugin opens them again when they are back.
            fail("sensor " + std::to_string(pipeline.info.id) + ": " + error.what());
        }
    }

    // What SIPL reports of a pipeline: a failure of the capture, the image processor, the
    // sensor or its link loses the cameras at once. What it does not report shows as a sensor
    // that goes quiet, which the wait for an image catches.
    void read_notifications(Pipeline& pipeline)
    {
        using Notifier = nvsipl::NvSIPLPipelineNotifier;
        Notifier::NotificationData data{};
        while (pipeline.queues.notificationQueue != nullptr &&
               pipeline.queues.notificationQueue->Get(data, 0U) == NVSIPL_STATUS_OK)
        {
            switch (data.eNotifType)
            {
            // A failure of the cameras' link, and the kinds for which SIPL's documentation
            // has the pipeline stopped (Jetson Linux Developer Guide, "Camera SIPL
            // Notifications").
            case Notifier::NOTIF_ERROR_DESERIALIZER_FAILURE:
            case Notifier::NOTIF_ERROR_SERIALIZER_FAILURE:
            case Notifier::NOTIF_ERROR_SENSOR_FAILURE:
            case Notifier::NOTIF_ERROR_INTERNAL_FAILURE:
            case Notifier::NOTIF_ERROR_ICP_BAD_INPUT_STREAM:
            case Notifier::NOTIF_ERROR_ICP_CAPTURE_FAILURE:
            case Notifier::NOTIF_ERROR_ICP_EMB_DATA_PARSE_FAILURE:
            case Notifier::NOTIF_ERROR_ISP_PROCESSING_FAILURE:
            case Notifier::NOTIF_ERROR_ACP_PROCESSING_FAILURE:
            case Notifier::NOTIF_ERROR_CDI_SET_SENSOR_CTRL_FAILURE:
            case Notifier::NOTIF_ERROR_ICP_AUTH_OUT_OF_ORDER:
            case Notifier::NOTIF_ERROR_POWER_LOAD_SWITCH_FAILURE:
                throw std::runtime_error("SIPL reports a failure (notification " +
                                         std::to_string(static_cast<int>(data.eNotifType)) + ")");
            case Notifier::NOTIF_WARN_ICP_FRAME_DROP:
                ++m_dropped_by_sipl;
                break;
            default:
                // Warnings and errors that lose nothing by themselves: said once each, so that
                // what SIPL reports of a camera in trouble is in the log.
                if (data.eNotifType >= Notifier::NOTIF_WARN_ICP_FRAME_DROP &&
                    pipeline.notifications_said.insert(static_cast<int>(data.eNotifType)).second)
                {
                    m_logger->warn("sensor {}: SIPL sent notification {}, which the plugin does not act on",
                                   pipeline.info.id, static_cast<int>(data.eNotifType));
                }
                break;
            }
        }
    }

    // Waits for the image processor to finish an image it handed over, and reads what SIPL
    // says of the image. The image is the camera's from here, until it is given back. Nothing
    // for a frame SIPL dropped: its buffer goes straight back, as does one this throws for,
    // and the gap in the sensor's frame numbers says so to readers.
    std::optional<Image> complete(Pipeline& pipeline, HandedOver buffer, std::uint64_t handed_over)
    {
        auto* const image = dynamic_cast<INvSIPLClient::INvSIPLNvMBuffer*>(buffer.get());
        NvSciSyncFence fence = NvSciSyncFenceInitializer;
        const SIPLStatus fenced =
            image != nullptr ? image->GetEOFNvSciSyncFence(&fence) : nvsipl::NVSIPL_STATUS_BAD_ARGUMENT;
        const NvSciError waited = fenced == NVSIPL_STATUS_OK ?
                                      NvSciSyncFenceWait(&fence, pipeline.wait_context, COMPLETE_WAIT_US) :
                                      NvSciError_Success;
        NvSciSyncFenceClear(&fence);
        const std::int64_t ready_ns = now_ns();
        const std::vector<Buffer>& buffers = m_kept->sensors.at(pipeline.info.id).images;
        std::uint32_t slot = 0;
        if (fenced == NVSIPL_STATUS_OK && waited == NvSciError_Success)
        {
            const NvSciBufObj object = image->GetNvSciBufImage();
            if (object == nullptr || image->GetImageData().wasFrameDropped)
            {
                ++m_dropped_by_sipl;
                return std::nullopt;
            }
            while (slot < buffers.size() && buffers[slot].object != object)
            {
                ++slot;
            }
        }
        if (fenced != NVSIPL_STATUS_OK || waited != NvSciError_Success || slot == buffers.size())
        {
            must(fenced, "asking when an image is complete");
            must(waited, "waiting for an image to be complete");
            throw std::runtime_error("SIPL handed over a buffer that is not one of the camera's");
        }
        {
            const std::lock_guard<std::mutex> lock(m_images_mutex);
            pipeline.with_camera[slot] = buffer.release();
        }
        const INvSIPLClient::ImageMetaData& said = image->GetImageData();
        if (said.sensorExpInfo.expTimeValid && said.sensorExpInfo.gainValid)
        {
            pipeline.exposure = { static_cast<double>(said.sensorExpInfo.exposureTime[0]),
                                  static_cast<double>(said.sensorExpInfo.sensorGain[0]) };
        }
        Image result;
        result.slot = slot;
        // The sensor's own count of its frames where its image carries one; otherwise the
        // count of the images SIPL handed over.
        result.frame_number =
            said.frameSeqNumInfo.frameSeqNumValid ? said.frameSeqNumInfo.frameSequenceNumber : handed_over;
        result.start_of_frame_ns = core::camera::counter_ticks_to_ns(said.frameCaptureStartTSC);
        result.ready_ns = ready_ns;
        return result;
    }

    std::shared_ptr<Kept> m_kept;
    std::string m_platform_file;
    std::string m_configuration;
    DmabufLayout m_layout;
    std::shared_ptr<spdlog::logger> m_logger;
    std::vector<std::uint32_t> m_masks; // one for each deserializer: which of its links SIPL opens
    std::vector<std::unique_ptr<Pipeline>> m_pipelines;

    std::mutex m_mutex; // guards what SIPL has open, and bringing it up and down
    std::unique_ptr<INvSIPLCameraQuery> m_query;
    std::unique_ptr<nvsipl::sensorconfig::SensorSystemConfig> m_system;
    std::unique_ptr<INvSIPLCamera> m_camera;
    bool m_initialised = false; // Init() passed, and Deinit() is due
    bool m_started = false; // Start() was called, and Stop() is due
    bool m_capturing = false; // the sensors' threads run

    std::mutex m_images_mutex; // guards with_camera of every pipeline, and with it handing images back

    std::atomic<std::uint64_t> m_dropped_by_sipl{ 0 };
    std::atomic<bool> m_stopping{ false };
    std::atomic<bool> m_lost{ false };
};

class SiplSource final : public CameraSource
{
public:
    SiplSource(const Wanted& wanted, std::shared_ptr<SiplRig> rig)
        : m_id(wanted.id),
          m_sensors(wanted.sensors),
          m_rig(std::move(rig)),
          m_logger(isaaccapture::Logger::get("isaaccapture.camera.SiplSource"))
    {
        const bool pair = m_sensors.size() == 2;
        m_group.id = m_id;
        for (std::size_t i = 0; i < m_sensors.size(); ++i)
        {
            const SensorInfo& sensor = m_rig->sensor(m_sensors[i]);
            StreamDescription stream;
            stream.id = m_id + "/" + (pair ? (i == 0 ? "left" : "right") : "0");
            stream.pixel_format = PixelFormat::NV12;
            stream.width = sensor.width;
            stream.height = sensor.height;
            stream.frame_rate = sensor.fps;
            // SIPL stamps the start of frame, which is when the first row leaves the sensor:
            // the end of that row's exposure.
            stream.capture_moment = CaptureMoment::EXPOSURE_END;
            // What the image processor makes, and its buffers say so: BT.709 over the whole
            // of 0 to 255.
            stream.color_range = ColorRange::FULL;
            stream.color_matrix = ColorMatrix::BT709;
            core::camera::describe_dmabuf_stream(stream, m_rig->first_buffer(m_sensors[i]));
            m_group.streams.push_back(stream);
        }
        m_frame_duration_ns = static_cast<std::uint64_t>(1e9 / std::max(m_group.streams.front().frame_rate, 1.0));
    }

    ~SiplSource() override
    {
        stop();
    }

    GroupDescription describe() const override
    {
        return m_group;
    }

    std::uint32_t backend_reserve() const override
    {
        return SIPL_RESERVE;
    }

    std::vector<UniqueFd> own_dmabufs(std::size_t stream, std::uint32_t slot_count) override
    {
        return m_rig->buffers_of(m_sensors.at(stream), slot_count);
    }

    void start(FrameOutput& output) override
    {
        m_output = &output;
        m_pairs = PairMatcher<Image>(m_frame_duration_ns / 2);
        m_frame_sets = 0;
        m_published_ns = now_ns();
        m_logged = std::chrono::steady_clock::now();
        // The slots that are free now are the ones SIPL is given. One a reader still holds,
        // of a camera that comes back, is not: it stays out until the cameras are opened again.
        std::vector<Joining> joining(m_sensors.size());
        {
            const std::lock_guard<std::mutex> lock(m_free_mutex);
            m_free.assign(m_sensors.size(), {});
            m_collecting = true;
        }
        output.on_slot_free([this](std::size_t stream, std::uint32_t slot) { slot_is_free(stream, slot); });
        {
            const std::lock_guard<std::mutex> lock(m_free_mutex);
            m_collecting = false;
            for (std::size_t stream = 0; stream < m_sensors.size(); ++stream)
            {
                std::ranges::sort(m_free[stream]);
                joining[stream].sensor = m_sensors[stream];
                joining[stream].free_slots = std::move(m_free[stream]);
                joining[stream].deliver = [this, stream](const Image& image) { deliver(stream, image); };
            }
        }
        m_rig->join(std::move(joining));
    }

    bool lost() const override
    {
        return m_rig->lost();
    }

    void stop() override
    {
        m_rig->leave();
    }

private:
    // Called by the library for each slot that nobody holds, on whichever thread let go of
    // it: SIPL gets the buffer back to capture into.
    void slot_is_free(std::size_t stream, std::uint32_t slot)
    {
        {
            const std::lock_guard<std::mutex> lock(m_free_mutex);
            if (m_collecting)
            {
                m_free[stream].push_back(slot);
                return;
            }
        }
        m_rig->give_back(m_sensors[stream], slot);
    }

    // Passes an image on: published at once for a single sensor, and for a pair when both
    // images of one moment are there. The buffer of an image that finds no partner goes
    // straight back to SIPL.
    void deliver(std::size_t stream, const Image& image)
    {
        if (m_sensors.size() == 1)
        {
            publish({ &image, 1 });
            log_now_and_then();
            return;
        }
        if (image.start_of_frame_ns == 0)
        {
            throw std::runtime_error("SIPL does not say when sensor " + std::to_string(m_sensors[stream]) +
                                     " began its frame, and a pair is put together by that");
        }
        PairMatcher<Image>::Result result;
        {
            // Sensors that are triggered together begin their frames together: images less
            // than half a frame apart are of one moment. Published under the lock, so that
            // the frame sets of the two threads go out in order.
            const std::lock_guard<std::mutex> lock(m_pair_mutex);
            result = m_pairs.add(stream, image, image.start_of_frame_ns);
            if (result.pair)
            {
                publish(*result.pair);
                if (m_frame_sets == SETTLED_FRAME_SETS)
                {
                    m_logger->info("camera '{}': sensor {} begins its frames {:+.3f} ms from sensor {}", m_id,
                                   m_sensors[1], static_cast<double>(result.apart_ns) / 1e6, m_sensors[0]);
                }
            }
        }
        // An image without a partner goes straight back to SIPL.
        for (std::size_t sensor = 0; sensor < result.dropped.size(); ++sensor)
        {
            if (result.dropped[sensor])
            {
                ++m_unpaired;
                m_rig->give_back(m_sensors[sensor], result.dropped[sensor]->slot);
            }
        }
        // Both sensors can deliver while no two of their images are of one moment: then no
        // frame set goes out, which is a camera that is gone too.
        const std::chrono::nanoseconds silence =
            std::max<std::chrono::nanoseconds>(SILENCE, std::chrono::nanoseconds(SILENT_FRAMES * m_frame_duration_ns));
        const std::chrono::nanoseconds wait =
            m_frame_sets == 0 ? std::max<std::chrono::nanoseconds>(FIRST_IMAGE, silence) : silence;
        if (now_ns() - m_published_ns > wait.count())
        {
            throw std::runtime_error("the two sensors of camera '" + m_id + "' made no pair for " +
                                     std::to_string(std::chrono::duration_cast<std::chrono::seconds>(wait).count()) +
                                     " seconds");
        }
        if (stream == 0)
        {
            log_now_and_then();
        }
    }

    // Publishes one frame set: set[i] is stream i's. The image processor has finished an
    // image when it is delivered, so readers may look at it from here.
    void publish(std::span<const Image> set)
    {
        std::array<ImageInfo, 2> images = {};
        FrameTimeline timeline;
        for (std::size_t stream = 0; stream < set.size(); ++stream)
        {
            m_output->claim(stream, set[stream].slot);
            images[stream].slot = set[stream].slot;
            images[stream].device_frame_id = set[stream].frame_number;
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
        m_output->publish({ images.data(), set.size() }, timeline);
        m_published_ns = now_ns();
        ++m_frame_sets;
    }

    // What was dropped since the last time, said at intervals and not for every image. On the
    // first stream's thread only.
    void log_now_and_then()
    {
        if (std::chrono::steady_clock::now() - m_logged < LOG_INTERVAL)
        {
            return;
        }
        m_logged = std::chrono::steady_clock::now();
        if (const std::uint64_t unpaired = m_unpaired.exchange(0); unpaired != 0)
        {
            m_logger->warn(
                "camera '{}': {} image(s) had no partner from the other sensor and were dropped", m_id, unpaired);
        }
        if (const std::uint64_t untimed = m_untimed.exchange(0); untimed != 0)
        {
            m_logger->warn(
                "camera '{}': {} frame set(s) went out without a capture time: the board's counter "
                "could not be placed on the host's clock",
                m_id, untimed);
        }
        if (const std::uint64_t dropped = m_rig->take_dropped(); dropped != 0)
        {
            m_logger->warn(
                "SIPL dropped {} frame(s); when readers hold too many frame sets it has no buffer to "
                "capture into",
                dropped);
        }
    }

    std::string m_id;
    std::vector<std::uint32_t> m_sensors; // one per stream: the sensor's pipeline index
    std::shared_ptr<SiplRig> m_rig;
    std::shared_ptr<spdlog::logger> m_logger;
    GroupDescription m_group;
    std::uint64_t m_frame_duration_ns = 0;
    FrameOutput* m_output = nullptr;

    std::mutex m_free_mutex; // guards m_collecting and m_free
    bool m_collecting = false; // the library is naming the slots that are free as the camera starts
    std::vector<std::vector<std::uint32_t>> m_free; // by stream

    std::mutex m_pair_mutex; // guards m_pairs, and keeps the frame sets of a pair in order
    PairMatcher<Image> m_pairs{ 0 }; // a pair's images until their partners come

    // The thread that publishes only: one sensor's own, or a pair's under m_pair_mutex.
    CounterClock m_clock;
    std::chrono::steady_clock::time_point m_logged;

    std::atomic<std::uint64_t> m_unpaired{ 0 };
    std::atomic<std::uint64_t> m_untimed{ 0 }; // frame sets without a capture time, since the last log
    std::atomic<std::uint64_t> m_frame_sets{ 0 }; // published since the camera started
    std::atomic<std::int64_t> m_published_ns{ 0 }; // when the last one was, or when the camera started
};

// What the backend keeps for as long as the plugin runs: the buffers, and what SIPL has open
// while a camera uses it.
struct Shared
{
    std::shared_ptr<Kept> kept = std::make_shared<Kept>();
    std::weak_ptr<SiplRig> rig;
};

std::vector<OpenedCamera> open(std::span<const CameraConfig> cameras, Shared& shared)
{
    // What is wrong with the configuration as written stops the plugin, before SIPL is asked
    // for anything.
    std::vector<Wanted> wanted;
    for (const CameraConfig& camera : cameras)
    {
        wanted.push_back(read_options(camera));
        const Wanted& first = wanted.front();
        const Wanted& last = wanted.back();
        // The cameras are sensors of one configuration: SIPL opens one in a process.
        if (last.platform_file != first.platform_file || last.configuration != first.configuration ||
            last.tuning_directory != first.tuning_directory || last.layout != first.layout)
        {
            OptionReader(camera).fail(
                "it names another platform file, configuration, tuning directory or "
                "layout than camera '" +
                first.id + "'; the cameras of this plugin are sensors of one SIPL configuration");
        }
        for (std::size_t other = 0; other + 1 < wanted.size(); ++other)
        {
            for (const std::uint32_t sensor : last.sensors)
            {
                if (std::ranges::find(wanted[other].sensors, sensor) != wanted[other].sensors.end())
                {
                    OptionReader(camera).fail("sensor " + std::to_string(sensor) + " is already a sensor of camera '" +
                                              cameras[other].id + "'");
                }
            }
        }
    }
    std::vector<OpenedCamera> opened;
    if (wanted.empty())
    {
        return opened;
    }
    std::string absent;
    try
    {
        if (const std::shared_ptr<SiplRig> open_already = shared.rig.lock())
        {
            // Some of the plugin's cameras are still open: they are lost with these, and all
            // come back together.
            open_already->fail("camera '" + wanted.front().id +
                               "' has to be opened, and SIPL opens the plugin's cameras together");
            throw CameraNotThere("the plugin's other cameras are being closed: SIPL opens them all together");
        }
        const auto rig = std::make_shared<SiplRig>(shared.kept, wanted);
        shared.rig = rig;
        for (const Wanted& camera : wanted)
        {
            opened.push_back({ std::make_unique<SiplSource>(camera, rig), {} });
        }
        return opened;
    }
    catch (const std::invalid_argument&)
    {
        throw;
    }
    catch (const std::exception& error)
    {
        absent = error.what();
    }
    // SIPL cannot bring the cameras up: none of them is there.
    opened.clear();
    for (std::size_t i = 0; i < wanted.size(); ++i)
    {
        opened.push_back({ nullptr, absent });
    }
    return opened;
}

} // namespace

Backend sipl_backend()
{
    const auto shared = std::make_shared<Shared>();
    // No looking for cameras: which sensors a board has is what its platform file says, and
    // which of them are a pair is for the configuration to say.
    return { BACKEND_NAME, "cameras on a Jetson's GMSL links through SIPL",
             [shared](std::span<const CameraConfig> cameras) { return open(cameras, *shared); } };
}

} // namespace plugins::camera_sipl
