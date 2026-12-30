// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_replay/replay_backend.hpp"

#include <camera_replay_recording/recording.hpp>
#include <log_bridge/logger.hpp>
#include <media_codec/decoder.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace plugins::camera_replay
{

using core::camera::Backend;
using core::camera::CameraConfig;
using core::camera::CameraSource;
using core::camera::FrameOutput;
using core::camera::FrameTimeline;
using core::camera::GroupDescription;
using core::camera::ImageInfo;
using core::camera::OpenedCamera;
using core::camera::StreamDescription;
using core::camera::WritableImage;
using core::media_codec::Decoder;
using core::media_codec::Image;
using core::media_codec::Packet;

namespace
{

constexpr const char* BACKEND_NAME = "replay";

// Playback that is further behind its schedule than this does not catch up: the schedule
// starts again from now. A decoder slower than `fps` gets there, and a process that was stopped.
constexpr std::chrono::seconds LATE_LIMIT(1);

using Clock = std::chrono::steady_clock;

std::int64_t ns_of(Clock::time_point time)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

// The cameras whose recording has played to its end, with `loop` off: they stay away. A
// camera's thread adds it, and the backend asks when the plugin looks for the camera again.
class Ended
{
public:
    void add(const std::string& camera)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_cameras.insert(camera);
    }

    bool contains(const std::string& camera)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        return m_cameras.contains(camera);
    }

private:
    std::mutex m_mutex;
    std::set<std::string> m_cameras;
};

class ReplaySource final : public CameraSource
{
public:
    /**
     * @throws std::invalid_argument for an option the backend does not accept, and for a
     * recording the plugin does not play.
     */
    ReplaySource(const CameraConfig& config, std::shared_ptr<Ended> ended)
        : m_ended(std::move(ended)), m_logger(isaaccapture::Logger::get("isaaccapture.camera.ReplaySource"))
    {
        Wanted wanted = read_options(config);
        m_recordings = std::move(wanted.recordings);
        m_decoders.resize(m_recordings.size());
        m_fps = wanted.fps;
        m_loop = wanted.loop;
        m_group.id = config.id;
        m_backend = config.backend;
    }

    ~ReplaySource() override
    {
        stop();
    }

    /**
     * @brief Starts a decoder for each recording and decodes its first frame, which says what
     * the stream is: the size, the layout and the color of its images.
     * @throws std::runtime_error when the device fails: no driver, no device, or a CUDA
     * error while the decoder sets itself up, such as no memory or no free decoder session.
     * @throws std::invalid_argument when the decoder does not take a recording: that is the
     * recording's doing, and looking again does not change it.
     * A camera that is not opened keeps no decoder: a decoder is a session of the device,
     * which has few, and a camera that waits would hold one it cannot use.
     */
    void discover()
    {
        try
        {
            start_decoders();
        }
        catch (...)
        {
            release_decoders();
            throw;
        }
    }

    void start_decoders()
    {
        release_decoders();
        m_group.streams.clear();
        for (std::size_t i = 0; i < m_recordings.size(); ++i)
        {
            const Recording& recording = m_recordings[i];
            try
            {
                m_decoders[i] = std::make_unique<Decoder>(
                    recording.codec == Codec::H264 ? core::media_codec::Codec::H264 : core::media_codec::Codec::HEVC);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error(std::string("the hardware video decoder cannot be started: ") + error.what());
            }
            std::optional<StreamDescription> stream;
            std::string refusal = "its first frame gave no image, as in a stream with B-frames";
            try
            {
                Packet packet = packet_of(recording, 0, 0);
                m_decoders[i]->decode(packet,
                                      [&](const Image& image) -> Decoder::Destination
                                      {
                                          stream = image.stream;
                                          return {}; // the image itself is decoded when it is played
                                      });
            }
            catch (const std::exception& error)
            {
                stream.reset();
                refusal = error.what();
                // The decoder has one kind of error. One that carries a CUDA error's name
                // is the driver's answer, which a busy device gives for any recording:
                // the camera waits. What the decoder says of the stream has no such name.
                if (refusal.find("CUDA_ERROR_") != std::string::npos)
                {
                    throw std::runtime_error("the hardware video decoder failed on the first frame of '" +
                                             recording.path + "': " + refusal);
                }
            }
            if (!stream)
            {
                throw std::invalid_argument("camera '" + m_group.id + "' (" + m_backend + " backend): recording '" +
                                            recording.path + "' cannot be decoded: " + refusal);
            }
            stream->id = m_group.id + "/" + recording.name;
            stream->frame_rate = m_fps;
            m_group.streams.push_back(std::move(*stream));
        }
        m_logger->info("camera '{}' plays {} frame(s) at {} fps, loop {}", m_group.id,
                       m_recordings.front().units.size(), m_fps,
                       m_loop == Loop::ON  ? "on" :
                       m_loop == Loop::OFF ? "off" :
                                             "seamless");
    }

    GroupDescription describe() const override
    {
        return m_group;
    }

    void start(FrameOutput& output) override
    {
        // A camera that ended or failed has given its decoders back, and plays no more.
        if (m_thread.joinable() || m_decoders.empty() || !m_decoders.front())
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
    // The camera's thread. An error must not leave it, which would end the process: the plugin
    // goes on with its other cameras. The camera is not marked lost, because the recording
    // would meet the error again: it is served again when the plugin is started again.
    void run(FrameOutput& output)
    {
        try
        {
            play(output);
        }
        catch (const std::exception& error)
        {
            m_logger->error("camera '{}' stopped delivering frames: {}", m_group.id, error.what());
        }
        // Stopped, at its end or failed, the camera decodes no more, and this thread was
        // the decoders' only user: their sessions go back to the device.
        if (!m_stopping)
        {
            release_decoders();
        }
    }

    void release_decoders()
    {
        for (std::unique_ptr<Decoder>& decoder : m_decoders)
        {
            decoder.reset();
        }
    }

    void play(FrameOutput& output)
    {
        const std::uint64_t length = m_recordings.front().units.size();
        std::vector<ImageInfo> images(m_recordings.size());
        std::vector<std::optional<WritableImage>> slots(m_recordings.size());
        // Frames are due on one schedule from `began`, not a period after the one before, so
        // that the time a frame takes to decode does not add up.
        Clock::time_point began = Clock::now();
        std::uint64_t scheduled = 0; // frames since `began`
        bool told_of_late = false;
        for (std::uint64_t capture = 0;; ++capture, ++scheduled)
        {
            const std::uint64_t index = capture % length;
            if (index == 0 && capture != 0 && m_loop == Loop::OFF)
            {
                // The end of the recording is the end of the camera: it is gone, and stays away.
                m_logger->info(
                    "camera '{}' played its recording to the end and, with loop=off, publishes no more", m_group.id);
                m_ended->add(m_group.id);
                m_lost = true;
                return;
            }
            Clock::time_point due = began + std::chrono::nanoseconds(scheduled * 1'000'000'000 / m_fps);
            if (Clock::now() - due > LATE_LIMIT)
            {
                if (!told_of_late)
                {
                    told_of_late = true;
                    m_logger->warn("camera '{}' fell more than {} s behind its {} fps; its schedule starts again from now",
                                   m_group.id, LATE_LIMIT.count(), m_fps);
                }
                began = due = Clock::now();
                scheduled = 0;
            }
            if (!sleep_until(due))
            {
                return;
            }
            if (index == 0 && capture != 0 && m_loop == Loop::ON && length > 1)
            {
                // The first frame does not follow the last: readers see a new generation.
                // A recording of one frame is a still picture, which follows itself.
                output.restart();
            }
            FrameTimeline timeline;
            timeline.capture_ns = ns_of(due);
            if (decode(output, capture, index, slots))
            {
                for (std::size_t stream = 0; stream < slots.size(); ++stream)
                {
                    images[stream] = {};
                    images[stream].slot = slots[stream]->slot;
                    images[stream].device_frame_id = capture;
                    // The recording's own clock, in frame periods: a frame's place in it, and
                    // for a seamless loop, whose last frame the first one follows, the time played.
                    images[stream].device_time_ns =
                        static_cast<std::int64_t>((m_loop == Loop::SEAMLESS ? capture : index) * 1'000'000'000 / m_fps);
                    slots[stream].reset();
                }
                timeline.sdk_ready_ns = ns_of(Clock::now());
                output.publish(images, timeline);
            }
        }
    }

    // Sleeps until `due` in steps short enough for stop() to be prompt at any frame rate.
    // False when the camera was stopped meanwhile.
    bool sleep_until(Clock::time_point due) const
    {
        constexpr std::chrono::milliseconds LONGEST_STEP(50);
        while (!m_stopping)
        {
            const auto now = Clock::now();
            if (now >= due)
            {
                return true;
            }
            std::this_thread::sleep_until(std::min(due, now + LONGEST_STEP));
        }
        return false;
    }

    /**
     * @brief Decodes frame `index` of every recording, each into a slot of its stream. Every
     * frame is decoded, also one that is not published: the frames after it refer to it.
     * @return false when the frame set is dropped, with no slot taken: a stream has no free slot.
     * @throws std::runtime_error, naming the frame and the recording, when the decoder fails
     * or gives no image for the frame.
     */
    bool decode(FrameOutput& output,
                std::uint64_t capture,
                std::uint64_t index,
                std::vector<std::optional<WritableImage>>& slots)
    {
        bool whole = true;
        for (std::size_t stream = 0; stream < m_recordings.size(); ++stream)
        {
            const Recording& recording = m_recordings[stream];
            const StreamDescription& described = m_group.streams[stream];
            bool decoded = false;
            // The decoder was given the first frame once before, as 0, when the camera was opened.
            Packet packet = packet_of(recording, index, capture + 1);
            try
            {
                const bool written = m_decoders[stream]->decode(
                    packet,
                    [&](const Image& image) -> Decoder::Destination
                    {
                        decoded = true;
                        // The frames of one index are one frame set: an image of another
                        // frame, from a decoder that lags, would pair the wrong ones.
                        if (image.sequence != packet.sequence)
                        {
                            throw std::runtime_error("the decoder gave the image of another frame");
                        }
                        if (image.stream.width != described.width || image.stream.height != described.height ||
                            image.stream.slot_bytes != described.slot_bytes ||
                            image.stream.color_range != described.color_range ||
                            image.stream.color_matrix != described.color_matrix)
                        {
                            throw std::runtime_error(
                                "the size or the color of its image changes, and a camera's "
                                "streams stay as they were described");
                        }
                        // Without a slot for every stream the frame set is dropped.
                        slots[stream] = whole ? output.acquire(stream) : std::nullopt;
                        return slots[stream] ? Decoder::Destination{ slots[stream]->cuda, described.slot_bytes } :
                                               Decoder::Destination{};
                    });
                if (!decoded)
                {
                    // The decoder keeps what it was told of a frame until the frame's image
                    // comes, so one without an image is not passed over: it ends the camera.
                    throw std::runtime_error("the decoder gave no image for it");
                }
                whole = whole && written && slots[stream].has_value();
            }
            catch (const std::exception& error)
            {
                give_back(output, slots);
                throw std::runtime_error("frame " + std::to_string(index) + " of '" + recording.path +
                                         "': " + error.what());
            }
        }
        if (!whole)
        {
            give_back(output, slots);
        }
        return whole;
    }

    static void give_back(FrameOutput& output, std::vector<std::optional<WritableImage>>& slots)
    {
        for (std::size_t stream = 0; stream < slots.size(); ++stream)
        {
            if (slots[stream])
            {
                output.abandon(stream, slots[stream]->slot);
                slots[stream].reset();
            }
        }
    }

    // Frame `index` of a recording as the decoder takes it. `sequence` numbers what the decoder
    // is given, without a gap: a recording's first frame is a keyframe, which the decoder takes
    // after the last frame as it takes any keyframe, so a loop costs no new decoder.
    static Packet packet_of(const Recording& recording, std::uint64_t index, std::uint64_t sequence)
    {
        const AccessUnit& unit = recording.units[index];
        Packet packet;
        packet.bytes = recording.file.bytes().subspan(unit.offset, unit.size);
        packet.sequence = sequence;
        packet.keyframe = unit.keyframe;
        return packet;
    }

    std::shared_ptr<Ended> m_ended;
    std::shared_ptr<spdlog::logger> m_logger;
    std::vector<Recording> m_recordings; // one per stream, in the order of the streams
    std::vector<std::unique_ptr<Decoder>> m_decoders; // one per recording
    std::uint32_t m_fps = 30;
    Loop m_loop = Loop::ON;
    GroupDescription m_group;
    std::string m_backend; // the backend's name, for what is refused
    std::thread m_thread;
    std::atomic<bool> m_stopping{ false };
    std::atomic<bool> m_lost{ false };
};

// What the backend keeps from one call to the next.
struct State
{
    std::shared_ptr<Ended> ended = std::make_shared<Ended>();
    // Cameras whose recordings are read and whose decoder could not be started: they wait
    // here, so that a recording is read once however often the plugin looks.
    std::map<std::string, std::unique_ptr<ReplaySource>> waiting;
    // Cameras whose recording the decoder refused after they had waited, with the reason:
    // they stay away, and no decoder is started for them again.
    std::map<std::string, std::string> refused;
};

std::vector<OpenedCamera> open(std::span<const CameraConfig> cameras, State& state)
{
    // Each camera has files and decoders of its own, so there is nothing to open once for them all.
    std::vector<OpenedCamera> opened;
    for (const CameraConfig& camera : cameras)
    {
        if (state.ended->contains(camera.id))
        {
            opened.push_back({ nullptr, "its recording has played to the end; with loop=off that ends the camera" });
            continue;
        }
        if (const auto refused = state.refused.find(camera.id); refused != state.refused.end())
        {
            opened.push_back({ nullptr, refused->second });
            continue;
        }
        std::unique_ptr<ReplaySource>& source = state.waiting[camera.id];
        const bool waited = source != nullptr;
        if (!waited)
        {
            // Options and recordings are checked before the decoder is touched, so what is
            // wrong with them is an error whether or not the machine can decode.
            source = std::make_unique<ReplaySource>(camera, state.ended);
        }
        try
        {
            source->discover();
        }
        catch (const std::invalid_argument& unplayable)
        {
            // A recording the decoder does not take is wrong as written. It stops a plugin
            // that starts; a camera that waited for its decoder is left out for good instead,
            // so that the plugin's other cameras go on.
            const std::string reason = unplayable.what();
            state.waiting.erase(camera.id);
            if (!waited)
            {
                throw;
            }
            state.refused[camera.id] = reason;
            opened.push_back({ nullptr, reason });
            continue;
        }
        catch (const std::exception& absent)
        {
            opened.push_back({ nullptr, absent.what() });
            continue;
        }
        opened.push_back({ std::move(source), {} });
        state.waiting.erase(camera.id);
    }
    return opened;
}

} // namespace

Backend replay_backend()
{
    const auto state = std::make_shared<State>();
    return { BACKEND_NAME, "recorded H.264 and HEVC video files, played as cameras",
             [state](std::span<const CameraConfig> cameras) { return open(cameras, *state); } };
}

} // namespace plugins::camera_replay
