// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera/camera_host.hpp"

#include "inc/camera/cuda_pool.hpp"
#include "inc/camera/dmabuf_pool.hpp"
#include "inc/camera/endpoint.hpp"
#include "inc/camera/host_pool.hpp"
#include "inc/camera/imu_ring.hpp"

#include <log_bridge/logger.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace core::camera
{

namespace
{

// How much of what an inertial sensor measures its ring holds, when the camera does not say.
constexpr double IMU_RING_SECONDS = 2.0;

// One stream's slots, in the kind of memory the stream is described with.
struct StreamPool
{
    std::unique_ptr<HostPool> host;
    std::unique_ptr<CudaPool> cuda;
    std::unique_ptr<DmabufPool> dmabuf;

    std::uint32_t slot_count() const
    {
        return host ? host->slot_count() : cuda ? cuda->slot_count() : dmabuf->slot_count();
    }

    // What a reader maps the stream's memory from: the pool's descriptor, or one per slot.
    void add_descriptors_to(std::vector<int>& descriptors) const
    {
        if (dmabuf)
        {
            for (std::uint32_t slot = 0; slot < dmabuf->slot_count(); ++slot)
            {
                descriptors.push_back(dmabuf->descriptor(slot));
            }
        }
        else
        {
            descriptors.push_back(host ? host->descriptor() : cuda->descriptor());
        }
    }
};

const char* name_of(const StreamPool& pool)
{
    return pool.host ? "host" : pool.cuda ? "CUDA" : "dmabuf";
}

// One camera's way into the publisher: slots come from the camera's own pools.
class PoolOutput final : public FrameOutput
{
public:
    PoolOutput(Publisher& publisher, GroupId group, std::vector<StreamPool>& pools, ImuRing* imu)
        : m_publisher(publisher), m_group(group), m_pools(pools), m_imu(imu)
    {
    }

    std::optional<WritableImage> acquire(std::size_t stream) override
    {
        const StreamPool& pool = m_pools.at(stream);
        if (pool.dmabuf)
        {
            throw std::logic_error(
                "the stream's slots are in dmabuf memory, which the SDK that is handed the "
                "buffers fills: on_slot_free() names them, slot_dmabuf() is one, claim() says "
                "which was filled");
        }
        const std::optional<std::uint32_t> slot = m_publisher.acquire_slot(m_group, stream);
        if (!slot)
        {
            return std::nullopt;
        }
        return pool.host ? WritableImage{ *slot, pool.host->slot(*slot), 0 } :
                           WritableImage{ *slot, {}, pool.cuda->slot(*slot) };
    }

    std::uint32_t slot_count(std::size_t stream) const override
    {
        return m_pools.at(stream).slot_count();
    }

    std::span<std::byte> slot_memory(std::size_t stream, std::uint32_t slot) override
    {
        const StreamPool& pool = m_pools.at(stream);
        if (!pool.host)
        {
            throw std::logic_error(std::string("the stream's slots are in ") + name_of(pool) + " memory, not host memory");
        }
        return pool.host->slot(slot);
    }

    CudaAddress slot_cuda_memory(std::size_t stream, std::uint32_t slot) override
    {
        const StreamPool& pool = m_pools.at(stream);
        if (!pool.cuda)
        {
            throw std::logic_error(std::string("the stream's slots are in ") + name_of(pool) + " memory, not CUDA memory");
        }
        return pool.cuda->slot(slot);
    }

    int slot_dmabuf(std::size_t stream, std::uint32_t slot) override
    {
        const StreamPool& pool = m_pools.at(stream);
        if (!pool.dmabuf)
        {
            throw std::logic_error(std::string("the stream's slots are in ") + name_of(pool) +
                                   " memory, not dmabuf memory");
        }
        return pool.dmabuf->descriptor(slot);
    }

    void claim(std::size_t stream, std::uint32_t slot) override
    {
        m_publisher.claim_slot(m_group, stream, slot);
    }

    void on_slot_free(SlotFreeCallback callback) override
    {
        m_publisher.set_slot_free_callback(m_group, std::move(callback));
    }

    void abandon(std::size_t stream, std::uint32_t slot) override
    {
        m_publisher.abandon_slot(m_group, stream, slot);
    }

    std::uint64_t publish(std::span<const ImageInfo> images, const FrameTimeline& timeline) override
    {
        return m_publisher.publish(m_group, images, timeline, m_imu != nullptr ? m_imu->written() : 0);
    }

    void add_imu(std::span<const ImuSample> samples) override
    {
        if (m_imu == nullptr)
        {
            throw std::logic_error("the camera described no inertial sensor, and hands over samples of one");
        }
        m_imu->write(samples);
    }

    void restart() override
    {
        m_publisher.restart_group(m_group);
    }

private:
    Publisher& m_publisher;
    GroupId m_group;
    std::vector<StreamPool>& m_pools;
    ImuRing* m_imu; // the samples of the camera's inertial sensor; null for a camera without one
};

// Whether a camera that comes back has the streams and the inertial sensor it left with: its
// group, the pools, the sample ring and what readers mapped all rest on them. Its parameters
// are not compared: readers keep the ones they were told.
bool same_streams(const GroupDescription& before, const GroupDescription& now)
{
    if (before.streams.size() != now.streams.size() || before.imu.has_value() != now.imu.has_value() ||
        (now.imu && before.imu->capacity != now.imu->capacity))
    {
        return false;
    }
    for (std::size_t i = 0; i < now.streams.size(); ++i)
    {
        const StreamDescription& a = before.streams[i];
        const StreamDescription& b = now.streams[i];
        bool same = a.id == b.id && a.pixel_format == b.pixel_format && a.memory == b.memory && a.width == b.width &&
                    a.height == b.height && a.plane_count == b.plane_count && a.slot_bytes == b.slot_bytes &&
                    a.slot_count == b.slot_count && a.frame_rate == b.frame_rate && a.cuda_device == b.cuda_device &&
                    a.dmabuf_layout == b.dmabuf_layout && a.block_height_log2 == b.block_height_log2;
        for (std::uint32_t plane = 0; same && plane < b.plane_count; ++plane)
        {
            same = a.planes[plane].offset_bytes == b.planes[plane].offset_bytes &&
                   a.planes[plane].stride_bytes == b.planes[plane].stride_bytes;
        }
        if (!same)
        {
            return false;
        }
    }
    return true;
}

struct Camera
{
    std::unique_ptr<CameraSource> source; // empty while the camera is lost
    std::string id;
    GroupId group = 0;
    std::vector<StreamPool> pools; // one per stream
    std::unique_ptr<ImuRing> imu; // for a camera with an inertial sensor
    std::unique_ptr<PoolOutput> output;
    PublisherStats logged; // the counters at the previous log_activity()
};

} // namespace

class CameraHost::Impl
{
public:
    explicit Impl(const std::string& endpoint_path)
        : endpoint(publisher, endpoint_path), logger(isaaccapture::Logger::get("isaaccapture.camera.CameraHost"))
    {
    }

    Publisher publisher;
    Endpoint endpoint;
    // Stable addresses: an output points at its camera's pools.
    std::vector<std::unique_ptr<Camera>> cameras;
    bool started = false;
    std::chrono::steady_clock::time_point activity_logged = std::chrono::steady_clock::now();
    std::shared_ptr<spdlog::logger> logger;
};

CameraHost::CameraHost(const std::string& endpoint_path) : m_impl(std::make_unique<Impl>(endpoint_path))
{
}

CameraHost::~CameraHost()
{
    stop();
}

void CameraHost::add_camera(std::unique_ptr<CameraSource> source, std::uint32_t slot_count, const Calibration& calibration)
{
    GroupDescription description = source->describe();
    apply_calibration(calibration, description);
    for (StreamDescription& stream : description.streams)
    {
        if (stream.slot_count == 0)
        {
            stream.slot_count = slot_count;
        }
    }
    if (description.imu && description.imu->capacity == 0 && std::isfinite(description.imu->rate))
    {
        // Room for what the sensor measures in a while, so that a reader which is away for
        // that long still finds every sample.
        const double samples = std::clamp(description.imu->rate * IMU_RING_SECONDS, 256.0, double{ MAX_IMU_SAMPLES });
        description.imu->capacity = static_cast<std::uint32_t>(samples);
    }
    // A description that is not usable is refused before any memory is allocated for it, and
    // a camera whose memory cannot be had is not published.
    if (const std::string problem = problem_with(description); !problem.empty())
    {
        throw std::invalid_argument(problem);
    }

    // A camera that was lost comes back into its group: readers kept their connections and
    // what they hold, and see the restart it was given when it left.
    for (const auto& known : m_impl->cameras)
    {
        if (known->id == description.id && !known->source)
        {
            if (!same_streams(m_impl->publisher.group_description(known->group), description))
            {
                throw std::invalid_argument("camera '" + description.id +
                                            "' came back with other streams or another inertial sensor than "
                                            "it had; its readers have the memory of the camera it was");
            }
            if (m_impl->started)
            {
                try
                {
                    source->start(*known->output);
                }
                catch (...)
                {
                    source->stop();
                    m_impl->publisher.detach_backend(known->group);
                    throw;
                }
            }
            known->source = std::move(source);
            m_impl->logger->info("camera '{}' is back", description.id);
            return;
        }
    }

    auto camera = std::make_unique<Camera>();
    camera->id = description.id;
    std::vector<int> descriptors;
    for (std::size_t index = 0; index < description.streams.size(); ++index)
    {
        const StreamDescription& stream = description.streams[index];
        StreamPool pool;
        if (stream.memory == MemoryKind::CUDA)
        {
            pool.cuda = std::make_unique<CudaPool>(stream.cuda_device, stream.slot_count, stream.slot_bytes);
        }
        else if (stream.memory == MemoryKind::DMABUF)
        {
            // The board's buffers, or the ones of a camera whose SDK fills only its own.
            std::vector<UniqueFd> own = source->own_dmabufs(index, stream.slot_count);
            pool.dmabuf = own.empty() ? std::make_unique<DmabufPool>(stream) :
                                        std::make_unique<DmabufPool>(stream, std::move(own));
        }
        else
        {
            pool.host = std::make_unique<HostPool>(stream.slot_count, stream.slot_bytes, "camera." + stream.id);
        }
        pool.add_descriptors_to(descriptors);
        camera->pools.push_back(std::move(pool));
    }
    if (description.imu)
    {
        camera->imu = std::make_unique<ImuRing>(description.imu->capacity, "camera." + description.id + ".imu");
        descriptors.push_back(camera->imu->descriptor());
    }
    const GroupId group = m_impl->publisher.add_group(description, source->backend_reserve());
    camera->group = group;
    m_impl->endpoint.set_group_memory(group, std::move(descriptors));
    camera->output = std::make_unique<PoolOutput>(m_impl->publisher, group, camera->pools, camera->imu.get());
    camera->source = std::move(source);

    const StreamDescription& first = description.streams.front();
    m_impl->logger->info(
        "camera '{}': {} stream(s), {}x{} at {:.2f} fps, {} slots of {} bytes each in {}", description.id,
        description.streams.size(), first.width, first.height, first.frame_rate, first.slot_count, first.slot_bytes,
        first.memory == MemoryKind::CUDA   ? "CUDA memory on " + cuda_device_name(first.cuda_device) :
        first.memory == MemoryKind::DMABUF ? std::string("dmabuf memory in ") +
                                                 (first.dmabuf_layout == DmabufLayout::BLOCKS ? "blocks" : "rows") :
                                             std::string("host memory"));
    // Added while the host serves, the camera starts at once; one that cannot start is
    // stopped again and stays without a source, as a camera that was lost does.
    if (m_impl->started)
    {
        try
        {
            camera->source->start(*camera->output);
        }
        catch (...)
        {
            camera->source->stop();
            m_impl->publisher.detach_backend(camera->group);
            camera->source.reset();
            m_impl->cameras.push_back(std::move(camera));
            throw;
        }
    }
    m_impl->cameras.push_back(std::move(camera));
}

std::vector<std::string> CameraHost::release_lost()
{
    std::vector<std::string> lost;
    for (const auto& camera : m_impl->cameras)
    {
        if (camera->source && camera->source->lost())
        {
            // Stopped first, so that nothing publishes; then what it had taken and not published
            // is free again, and only then is the source let go of. The group restarts here
            // and not when the camera is back: a reader that comes meanwhile would be shown
            // what the camera saw before it left.
            camera->source->stop();
            m_impl->publisher.detach_backend(camera->group);
            camera->output->restart();
            camera->source.reset();
            lost.push_back(camera->id);
        }
    }
    return lost;
}

void CameraHost::start()
{
    if (m_impl->started)
    {
        return;
    }
    m_impl->started = true;
    try
    {
        m_impl->endpoint.start();
        for (const auto& camera : m_impl->cameras)
        {
            if (camera->source)
            {
                camera->source->start(*camera->output);
            }
        }
    }
    catch (...)
    {
        // Nothing is left half started: the cameras that did start are stopped and readers
        // are not served, so start() can be called again.
        stop();
        throw;
    }
}

void CameraHost::stop()
{
    if (!m_impl->started)
    {
        return;
    }
    // Cameras first: nothing publishes into a pool or the endpoint once they have stopped.
    for (const auto& camera : m_impl->cameras)
    {
        if (camera->source)
        {
            camera->source->stop();
        }
    }
    m_impl->endpoint.stop();
    // What a camera had claimed and not published is free again, and no camera is told of a
    // slot any more: one that starts again is told of every free slot afresh.
    for (const auto& camera : m_impl->cameras)
    {
        m_impl->publisher.detach_backend(camera->group);
    }
    m_impl->started = false;
}

std::size_t CameraHost::camera_count() const
{
    return m_impl->cameras.size();
}

std::size_t CameraHost::reader_count() const
{
    return m_impl->endpoint.reader_count();
}

const Publisher& CameraHost::publisher() const
{
    return m_impl->publisher;
}

void CameraHost::log_activity()
{
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - m_impl->activity_logged).count();
    m_impl->activity_logged = now;
    for (const auto& camera : m_impl->cameras)
    {
        const PublisherStats stats = m_impl->publisher.stats(camera->group);
        const std::uint64_t published = stats.published - camera->logged.published;
        const std::uint64_t dropped = stats.no_free_slot - camera->logged.no_free_slot;
        const std::uint64_t unsent = stats.send_failures - camera->logged.send_failures;
        camera->logged = stats;
        m_impl->logger->info("camera '{}': {} frame sets in {:.1f} s ({:.1f} per second), {} reader(s) connected",
                             camera->id, published, seconds, seconds > 0.0 ? published / seconds : 0.0,
                             m_impl->endpoint.reader_count());
        if (dropped != 0 || unsent != 0)
        {
            m_impl->logger->warn(
                "camera '{}': dropped {} frame set(s) for lack of a free slot; {} event(s) "
                "were not taken by a reader",
                camera->id, dropped, unsent);
        }
    }
}

} // namespace core::camera
