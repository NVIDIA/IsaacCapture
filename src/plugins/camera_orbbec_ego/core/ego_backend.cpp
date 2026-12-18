// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device.hpp"
#include "inc/camera_orbbec_ego/stereo_pairs.hpp"

#include <camera/cuda_pool.hpp>
#include <log_bridge/logger.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace plugins::camera_orbbec_ego
{
namespace
{
using namespace core::camera;
using namespace std::chrono_literals;
using detail::device_ns;
using Clock = std::chrono::steady_clock;

std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

class EgoSource final : public CameraSource
{
public:
    EgoSource(std::shared_ptr<ob::Context> context,
              std::shared_ptr<ob::Device> device,
              const std::string& id,
              const Settings& settings)
        : m_context(std::move(context)),
          m_device(std::move(device)),
          m_group(settings.describe(id)),
          m_controls(*m_device, settings),
          m_video(m_device)
    {
        const auto config = configure_video(*m_device, settings, m_group);
        m_calibration_warnings = read_calibration(*m_device, m_group);
        m_convert.setFormatConvertType(FORMAT_MJPG_TO_NV12);
        m_video.start(config);
        m_controls.apply(m_video);
        if (settings.imu)
        {
            auto imu = std::make_shared<ob::Config>();
            const auto rate = settings.imu == 400 ? OB_SAMPLE_RATE_400_HZ : OB_SAMPLE_RATE_1_KHZ;
            imu->enableAccelStream(OB_ACCEL_FS_24g, rate);
            imu->enableGyroStream(OB_GYRO_FS_2000dps, rate);
            m_imu = std::make_unique<ob::Pipeline>(m_device);
            m_imu->start(imu);
        }
    }

    ~EgoSource() override
    {
        stop();
    }

    GroupDescription describe() const override
    {
        return m_group;
    }

    bool lost() const override
    {
        return m_lost;
    }

    void start(FrameOutput& output) override
    {
        if (m_video_thread.joinable())
            return;
        // Only report optional calibration failures for a source the host accepted.
        for (const auto& warning : m_calibration_warnings)
            m_logger->warn("camera '{}': {}", m_group.id, warning);
        m_stopping = false;
        m_video_thread = std::thread([this, &output] { capture(m_video, output); });
        if (m_imu)
            m_imu_thread = std::thread([this, &output] { capture(*m_imu, output); });
    }

    void stop() override
    {
        m_stopping = true;
        if (m_video_thread.joinable())
            m_video_thread.join();
        if (m_imu_thread.joinable())
            m_imu_thread.join();
    }

private:
    using StereoPairs = detail::StereoPairs<ob::Frame>;

    void capture(ob::Pipeline& pipeline, FrameOutput& output) noexcept
    {
        StereoPairs pairs(m_group.streams.front().frame_rate);
        try
        {
            const bool video = &pipeline == &m_video;
            auto deadline = Clock::now() + 10s;
            while (!m_stopping && !m_lost)
            {
                const auto frames = pipeline.waitForFrameset(100);
                if (frames && (video ? publish(*frames, pairs, output) : measure(*frames, output)))
                    deadline = Clock::now() + 3s;
                const auto now = Clock::now();
                if (video)
                    log_unpaired(pairs.take_due(now));
                if (now > deadline)
                    throw std::runtime_error(video ? "no complete stereo frame set" : "no paired IMU samples");
            }
        }
        catch (const std::exception& error)
        {
            report_loss(error.what());
        }
        catch (...)
        {
            report_loss("unknown SDK error");
        }
        log_unpaired(pairs.take_unpaired());
    }

    void log_unpaired(std::uint64_t count) const
    {
        if (count)
            m_logger->warn("camera '{}': dropped {} unpaired stereo image(s)", m_group.id, count);
    }

    void report_loss(const char* reason)
    {
        if (!m_stopping && !m_lost.exchange(true))
            m_logger->warn("camera '{}' stopped delivering data: {}", m_group.id, reason);
    }

    static bool measure(const ob::FrameSet& frames, FrameOutput& output)
    {
        const auto accel = frames.getFrame(OB_FRAME_ACCEL);
        const auto gyro = frames.getFrame(OB_FRAME_GYRO);
        if (!accel || !gyro || accel->getTimeStampUs() != gyro->getTimeStampUs())
            return false;
        const auto a = accel->as<ob::AccelFrame>()->getValue();
        const auto g = gyro->as<ob::GyroFrame>()->getValue();
        const ImuSample sample{ now_ns(), device_ns(*gyro), { a.x, a.y, a.z }, { g.x, g.y, g.z } };
        output.add_imu({ &sample, 1 });
        return true;
    }

    bool publish(const ob::FrameSet& frames, StereoPairs& pairs, FrameOutput& output)
    {
        const auto pair = pairs.match({ frames.getFrame(EYES[0]), frames.getFrame(EYES[1]) }, Clock::now());
        if (!pair)
            return false;
        FrameTimeline timeline;
        timeline.sdk_ready_ns = now_ns();
        std::array<ImageInfo, 2> images{};
        for (std::size_t i = 0; i < pair->size(); ++i)
        {
            const auto slot = output.acquire(i);
            if (!slot)
            {
                if (i != 0)
                    output.abandon(0, images[0].slot);
                return true;
            }
            const auto& stream = m_group.streams[i];
            const auto frame = (*pair)[i]->as<ob::VideoFrame>();
            if (frame->getFormat() != OB_FORMAT_MJPG || frame->getWidth() != stream.width ||
                frame->getHeight() != stream.height)
                throw std::runtime_error("unexpected EGO video profile");
            const auto pixels = m_convert.process(frame);
            if (!pixels || pixels->getFormat() != OB_FORMAT_NV12 || pixels->getDataSize() != stream.slot_bytes)
                throw std::runtime_error("invalid NV12 frame from EGO converter");
            const auto bytes = std::as_bytes(std::span{ pixels->getData(), stream.slot_bytes });
            if (stream.on_gpu())
                copy_to_cuda(stream.cuda_device, slot->cuda, bytes);
            else
            {
                if (slot->data.size() < bytes.size())
                    throw std::runtime_error("EGO host slot is too small for the NV12 frame");
                std::memcpy(slot->data.data(), bytes.data(), bytes.size());
            }
            images[i].slot = slot->slot;
            images[i].device_frame_id = frame->getIndex();
            images[i].device_time_ns = device_ns(*frame);
        }
        output.publish(images, timeline);
        return true;
    }

    std::shared_ptr<ob::Context> m_context;
    std::shared_ptr<ob::Device> m_device;
    GroupDescription m_group;
    std::vector<std::string> m_calibration_warnings;
    AppliedControls m_controls; // Restore after both pipelines release the device, including on startup failure.
    ob::FormatConvertFilter m_convert;
    ob::Pipeline m_video;
    std::unique_ptr<ob::Pipeline> m_imu;
    std::shared_ptr<spdlog::logger> m_logger = isaaccapture::Logger::get("isaaccapture.camera.OrbbecEgo");
    std::atomic<bool> m_stopping{ false };
    std::atomic<bool> m_lost{ false };
    std::thread m_video_thread;
    std::thread m_imu_thread;
};

struct EgoDevices
{
    std::shared_ptr<ob::Context> context;
    std::map<std::string, std::string> selections;

    std::shared_ptr<ob::DeviceList> enumerate()
    {
        if (!context)
            context = make_context();
        return context->queryDeviceList();
    }

    std::vector<OpenedCamera> open(std::span<const CameraConfig> cameras)
    {
        std::vector<Settings> settings;
        std::set<std::string> camera_ids;
        std::set<std::string> reserved;
        for (const auto& camera : cameras)
        {
            // The host keys calibration by camera id, even for devices that are absent.
            if (!camera_ids.insert(camera.id).second)
                throw std::invalid_argument("EGO camera id requested twice: " + camera.id);
            auto& options = settings.emplace_back(settings_for(camera));
            if (const auto selected = selections.find(camera.id); selected != selections.end())
                options.device = selected->second;
            if (!options.device.empty() && !reserved.insert(options.device).second)
                throw std::invalid_argument("EGO device requested twice: " + options.device);
        }
        // On a reopen the host passes only the cameras that are missing.
        for (const auto& [id, serial] : selections)
            reserved.insert(serial);
        std::vector<OpenedCamera> opened(cameras.size());
        std::shared_ptr<ob::DeviceList> devices;
        std::uint32_t count;
        try
        {
            devices = enumerate();
            count = devices->getCount();
        }
        catch (const std::exception& error)
        {
            for (auto& result : opened)
                result.absent = error.what();
            return opened;
        }
        const auto serial_at = [&](std::uint32_t index)
        { return devices->getPid(index) == EGO_PID ? identity(*devices, index) : std::string{}; };
        for (std::size_t i = 0; i < cameras.size(); ++i)
        {
            const auto& id = cameras[i].id;
            const auto open_source = [&](std::uint32_t index, const std::string& serial)
            {
                auto source = std::make_unique<EgoSource>(context, devices->getDevice(index), id, settings[i]);
                selections.try_emplace(id, serial);
                reserved.insert(serial);
                return source;
            };
            opened[i] = open_matching_device(settings[i].device, reserved, count, serial_at, open_source);
        }
        return opened;
    }
};
} // namespace

core::camera::Backend ego_backend()
{
    const auto devices = std::make_shared<EgoDevices>();
    return { "orbbec_ego", "Orbbec EGO stereo cameras through OrbbecSDK v2",
             [devices](std::span<const core::camera::CameraConfig> cameras) { return devices->open(cameras); },
             [devices]
             {
                 std::vector<core::camera::CameraConfig> found;
                 const auto list = devices->enumerate();
                 for (std::uint32_t i = 0; i < list->getCount(); ++i)
                 {
                     if (list->getPid(i) == EGO_PID)
                     {
                         const auto serial = identity(*list, i);
                         found.push_back(
                             { .id = "ego-" + serial, .backend = "orbbec_ego", .options = { { "device", serial } } });
                     }
                 }
                 return found;
             } };
}
} // namespace plugins::camera_orbbec_ego
