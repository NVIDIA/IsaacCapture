// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device.hpp"
#ifdef ORBBEC_EGO_HAS_NVJPEG
#    include "inc/camera_orbbec_ego/gpu_decoder.hpp"
#endif
#include "inc/camera_orbbec_ego/stereo_pairs.hpp"

#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#ifdef ORBBEC_EGO_HAS_LIBYUV
#    include <libyuv/convert.h>
#endif
#include <log_bridge/logger.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <map>
#include <optional>
#include <semaphore>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace plugins::camera_orbbec_ego
{
#ifdef ORBBEC_EGO_HAS_LIBYUV
void detail::decode_host(const core::camera::StreamDescription& stream,
                         std::span<const std::uint8_t> jpeg,
                         std::span<std::byte> slot)
{
    if (slot.size() < stream.slot_bytes)
        throw std::runtime_error("EGO host slot is too small for the NV12 frame");
    auto* y = reinterpret_cast<std::uint8_t*>(slot.data());
    auto* uv = y + stream.planes[1].offset_bytes;
    if (jpeg.empty() || libyuv::MJPGToNV12(jpeg.data(), jpeg.size(), y, stream.planes[0].stride_bytes, uv,
                                           stream.planes[1].stride_bytes, stream.width, stream.height, stream.width,
                                           stream.height) != 0)
        throw std::runtime_error("EGO MJPEG to NV12 decode failed with libyuv");
}
#endif

namespace
{
using namespace core::camera;
using namespace std::chrono_literals;
using detail::device_ns;
using Clock = std::chrono::steady_clock;
using StereoPairs = detail::StereoPairs<ob::Frame>;

std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

class EyeDecoder
{
public:
    void decode(const StreamDescription& stream, const std::shared_ptr<ob::VideoFrame>& frame, const WritableImage& slot)
    {
        if (frame->getFormat() != OB_FORMAT_MJPG || frame->getWidth() != stream.width ||
            frame->getHeight() != stream.height)
            throw std::runtime_error("unexpected EGO video profile");
#ifdef ORBBEC_EGO_HAS_LIBYUV
        if (!stream.on_gpu())
            return detail::decode_host(stream, { frame->getData(), frame->getDataSize() }, slot.data);
#endif
#ifdef ORBBEC_EGO_HAS_NVJPEG
        if (stream.on_gpu())
        {
            if (!m_gpu)
                m_gpu.emplace(stream);
            if (m_gpu->decode({ frame->getData(), frame->getDataSize() }, slot.cuda))
                return;
        }
#endif
        if (!m_converter)
        {
            m_converter.emplace().setFormatConvertType(FORMAT_MJPG_TO_NV12);
            if (stream.on_gpu())
                isaaccapture::Logger::get("isaaccapture.camera.OrbbecEgo")
                    ->info("stream '{}': decoding MJPEG with the SDK and uploading NV12", stream.id);
        }
        const auto pixels = m_converter->process(frame);
        if (!pixels || pixels->getFormat() != OB_FORMAT_NV12 || pixels->getDataSize() != stream.slot_bytes)
            throw std::runtime_error("invalid NV12 frame from EGO converter");
        const auto bytes = std::as_bytes(std::span{ pixels->getData(), stream.slot_bytes });
        if (stream.on_gpu())
            copy_to_cuda(stream.cuda_device, slot.cuda, bytes);
        else
        {
            if (slot.data.size() < bytes.size())
                throw std::runtime_error("EGO host slot is too small for the NV12 frame");
            std::memcpy(slot.data.data(), bytes.data(), bytes.size());
        }
    }

private:
#ifdef ORBBEC_EGO_HAS_NVJPEG
    std::optional<detail::GpuDecoder> m_gpu;
#endif
    std::optional<ob::FormatConvertFilter> m_converter;
};

class StereoDecoder
{
public:
    explicit StereoDecoder(const GroupDescription& group) : m_group(group), m_worker(&StereoDecoder::decode_right, this)
    {
    }

    ~StereoDecoder()
    {
        m_ready.release(); // Wake the idle worker with no pair before the jthread joins.
    }

    std::array<ImageInfo, 2> decode(const StereoPairs::Pair& pair, const std::array<WritableImage, 2>& slots)
    {
        // Both eyes borrow this pair and its slots until the worker finishes, even on a decode failure.
        Work work{ pair, slots };
        m_work = &work;
        m_ready.release();
        decode_eye(0, m_left);
        m_done.acquire();
        m_work = nullptr;
        for (const auto& error : work.errors)
            if (error)
                std::rethrow_exception(error);
        return work.images;
    }

private:
    struct Work
    {
        const StereoPairs::Pair& pair;
        const std::array<WritableImage, 2>& slots;
        std::array<ImageInfo, 2> images{};
        std::array<std::exception_ptr, 2> errors{};
    };

    void decode_right() noexcept
    {
        EyeDecoder right;
        for (;;)
        {
            m_ready.acquire();
            if (!m_work)
                return;
            decode_eye(1, right);
            m_done.release();
        }
    }

    void decode_eye(std::size_t i, EyeDecoder& decoder) noexcept
    {
        try
        {
            const auto& stream = m_group.streams[i];
            const auto& slot = m_work->slots[i];
            const auto frame = m_work->pair[i]->as<ob::VideoFrame>();
            decoder.decode(stream, frame, slot);
            auto& image = m_work->images[i];
            image.slot = slot.slot;
            image.device_frame_id = frame->getIndex();
            image.device_time_ns = device_ns(*frame);
        }
        catch (...)
        {
            m_work->errors[i] = std::current_exception();
        }
    }

    const GroupDescription& m_group;
    EyeDecoder m_left;
    Work* m_work = nullptr;
    std::binary_semaphore m_ready{ 0 };
    std::binary_semaphore m_done{ 0 };
    std::jthread m_worker;
};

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
        m_video_thread = std::thread([this, &output] { capture_video(output); });
        if (m_imu)
            m_imu_thread = std::thread([this, &output] { capture_imu(output); });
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
    static constexpr auto STARTUP_TIMEOUT = 10s;
    static constexpr std::uint32_t WAIT_MS = 100;

    static void check_deadline(Clock::time_point& deadline, Clock::time_point now, bool paired, const char* reason)
    {
        if (paired)
            deadline = now + 3s;
        else if (now > deadline)
            throw std::runtime_error(reason);
    }

    void capture_video(FrameOutput& output) noexcept
    {
        StereoPairs pairs(m_group.streams.front().frame_rate);
        on_thread(
            [&]
            {
                StereoDecoder decoder(m_group);
                auto deadline = Clock::now() + STARTUP_TIMEOUT;
                while (!m_stopping && !m_lost)
                {
                    const auto frames = m_video.waitForFrameset(WAIT_MS);
                    const bool paired = frames && publish(*frames, pairs, decoder, output);
                    const auto now = Clock::now();
                    log_unpaired(pairs.take_due(now));
                    check_deadline(deadline, now, paired, "no complete stereo frame set");
                }
            });
        log_unpaired(pairs.take_unpaired());
    }

    void capture_imu(FrameOutput& output) noexcept
    {
        on_thread(
            [&]
            {
                auto deadline = Clock::now() + STARTUP_TIMEOUT;
                while (!m_stopping && !m_lost)
                {
                    const auto frames = m_imu->waitForFrameset(WAIT_MS);
                    const bool paired = frames && measure(*frames, output);
                    check_deadline(deadline, Clock::now(), paired, "no paired IMU samples");
                }
            });
    }

    void on_thread(const auto& work) noexcept
    {
        try
        {
            work();
        }
        catch (const std::exception& error)
        {
            report_loss(error.what());
        }
        catch (...)
        {
            report_loss("unknown SDK error");
        }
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

    bool publish(const ob::FrameSet& frames, StereoPairs& pairs, StereoDecoder& decoder, FrameOutput& output)
    {
        const auto pair = pairs.match({ frames.getFrame(EYES[0]), frames.getFrame(EYES[1]) }, Clock::now());
        if (!pair)
            return false;
        FrameTimeline timeline;
        timeline.sdk_ready_ns = now_ns();
        std::array<WritableImage, 2> slots;
        for (std::size_t i = 0; i < slots.size(); ++i)
        {
            const auto slot = output.acquire(i);
            if (!slot)
            {
                if (i != 0)
                    output.abandon(0, slots[0].slot);
                return true;
            }
            slots[i] = *slot;
        }
        std::array<ImageInfo, 2> images;
        try
        {
            images = decoder.decode(*pair, slots);
        }
        catch (...)
        {
            for (std::size_t i = 0; i < slots.size(); ++i)
                output.abandon(i, slots[i].slot);
            throw;
        }
        output.publish(images, timeline);
        return true;
    }

    std::shared_ptr<ob::Context> m_context;
    std::shared_ptr<ob::Device> m_device;
    GroupDescription m_group;
    std::vector<std::string> m_calibration_warnings;
    AppliedControls m_controls; // Restore after both pipelines release the device, including on startup failure.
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
            try
            {
                opened[i] = open_matching_device(settings[i].device, reserved, count, serial_at, open_source);
            }
            catch (const std::invalid_argument& error)
            {
                OptionReader(cameras[i]).fail(error.what());
            }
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
