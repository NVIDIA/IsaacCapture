// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/pose_camera_reader/camera_reader_input.hpp"

#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <camera/endpoint_path.hpp>
#include <camera/types.hpp>
#include <camera/unique_fd.hpp>
#include <log_bridge/logger.hpp>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/timerfd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <poll.h>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace pose_provider
{

namespace
{

namespace camera = core::camera;

constexpr const char* kLoggerName = "isaaccapture.plugins.pose_provider.CameraReaderInput";

// Between attempts to subscribe while the camera plugin or its group is missing.
constexpr std::chrono::milliseconds kRetryPeriod{ 200 };

// From the group's first frame set on, no frame set for this many frame periods of the left stream, within these
// limits, fails the input. The upper limit only keeps the arithmetic finite for a near-zero rate.
constexpr double kStallPeriods = 10.0;
constexpr std::chrono::milliseconds kMinStall{ 1'000 };
constexpr std::chrono::milliseconds kMaxStall{ 60'000 };

// What the connect thread hands over: the subscription and its description, or why there is none.
struct Connection
{
    std::optional<camera::CameraReader> reader;
    SourceDescription description;
    std::array<std::size_t, 2> streams{}; // The left and right streams' places in the group.
    std::chrono::milliseconds stall_limit{};
    std::string failure;
};

// Shared by the input and its connect thread.
struct ConnectSlot
{
    // An eventfd, readable once the input stops the thread; its retry wait polls it. Not a condition variable: GCC 11's
    // ThreadSanitizer does not intercept the steady-clock wait, and reports a double lock.
    camera::UniqueFd stopped;
    std::mutex mutex;
    std::optional<Connection> connection; // Set at most once, by the thread, and never after a stop.
};

// The reader's window of one frame set, shared with the lease of the frame handed out, which may outlive the input.
// The control thread makes every access but the connect thread's notify().
struct Window
{
    camera::UniqueFd wake; // An eventfd in the input's wait descriptor.
    bool held = false;
    // The left and right eyes' images copied from a GPU, sized at subscription; the held frame points into them.
    std::array<std::vector<std::byte>, 2> staging;
};

// Makes an eventfd readable. Its counter cannot overflow here, so the write does not fail.
void notify(int eventfd) noexcept
{
    const uint64_t one = 1;
    [[maybe_unused]] const ssize_t written = ::write(eventfd, &one, sizeof(one));
}

// Reads an eventfd's or a timerfd's count, which leaves it unreadable. 0 when it was not readable.
uint64_t drain(int fd) noexcept
{
    uint64_t count = 0;
    return ::read(fd, &count, sizeof(count)) == static_cast<ssize_t>(sizeof(count)) ? count : 0;
}

// Starts a timerfd to expire once after @p after; zero stops it. Either way it is left unreadable.
int set_timer(int timer, std::chrono::milliseconds after) noexcept
{
    itimerspec spec{};
    spec.it_value.tv_sec = static_cast<time_t>(after.count() / 1'000);
    spec.it_value.tv_nsec = static_cast<long>(after.count() % 1'000) * 1'000'000;
    return ::timerfd_settime(timer, 0, &spec, nullptr);
}

// One frame set handed out as a StereoFrame, or already given back when both images were copied from a GPU. Its end
// gives the frame set back and frees the window.
struct Lease
{
    Lease(camera::FrameSet taken, std::shared_ptr<Window> owner) : frames(std::move(taken)), window(std::move(owner))
    {
        window->held = true;
    }

    ~Lease()
    {
        frames.release();
        window->held = false;
        notify(window->wake.get());
    }

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

    camera::FrameSet frames;
    std::shared_ptr<Window> window;
};

std::string* option_field(CameraSource& source, std::string_view key)
{
    if (key == "left")
    {
        return &source.left_stream;
    }
    if (key == "right")
    {
        return &source.right_stream;
    }
    if (key == "instance")
    {
        return &source.instance;
    }
    if (key == "endpoint")
    {
        return &source.endpoint;
    }
    return nullptr;
}

const char* format_name(camera::PixelFormat format)
{
    switch (format)
    {
    case camera::PixelFormat::BGRA8:
        return "BGRA8";
    case camera::PixelFormat::RGBA8:
        return "RGBA8";
    case camera::PixelFormat::NV12:
        return "NV12";
    case camera::PixelFormat::GRAY8:
        return "GRAY8";
    case camera::PixelFormat::YUYV:
        return "YUYV";
    }
    return "an unknown format";
}

// The camera interface marks an unknown time with TIME_UNKNOWN; every other value, 0 included, is a time.
std::optional<int64_t> known_time(int64_t ns)
{
    return ns == camera::TIME_UNKNOWN ? std::nullopt : std::optional<int64_t>(ns);
}

// kStallPeriods frame periods of the left stream, clamped to [kMinStall, kMaxStall]; kMinStall for an unknown rate,
// which the camera interface gives as 0.
std::chrono::milliseconds stall_limit(double frame_rate)
{
    if (!(frame_rate > 0.0))
    {
        return kMinStall;
    }
    const double ms = std::clamp(kStallPeriods * 1'000.0 / frame_rate, static_cast<double>(kMinStall.count()),
                                 static_cast<double>(kMaxStall.count()));
    return std::chrono::milliseconds(std::llround(ms));
}

// The stall failure's account of why the frame sets skipped since the last usable one were not usable.
std::string skipped_cause(bool without_capture_time, bool flagged)
{
    if (without_capture_time && flagged)
    {
        return ": its frame sets have no capture time, or the camera SDK flags them as suspect";
    }
    if (flagged)
    {
        return ": the camera SDK flags its frame sets as suspect";
    }
    return without_capture_time ? ": its frame sets have no capture time" : "";
}

// The bytes of a stream's image from its first row to the last row's pixels, as ImageView::plane() gives them.
std::size_t image_bytes(const camera::StreamDescription& stream)
{
    const camera::PlaneSize size = camera::plane_size_of(stream.pixel_format, stream.width, stream.height, 0);
    return static_cast<std::size_t>(stream.planes[0].stride_bytes * (size.rows - 1) + size.row_bytes);
}

// The Subscribed line's note on an eye whose images the input copies to host memory.
const char* staging_note(const camera::StreamDescription& stream)
{
    return stream.on_gpu() ? " (on a GPU, copied to host memory for each frame)" : "";
}

// Fills @p out's description and stream places for the configured pair of @p group, or returns why it cannot be read
// here. The source declares no backend or device, so those stay absent.
std::string describe(const camera::GroupDescription& group, const CameraSource& source, Connection& out)
{
    out.description = SourceDescription{};
    const std::array<const std::string*, 2> ids{ &source.left_stream, &source.right_stream };
    const std::array<camera::StreamDescription*, 2> eyes{ &out.description.left, &out.description.right };
    for (std::size_t eye = 0; eye < eyes.size(); ++eye)
    {
        const auto found = std::find_if(group.streams.begin(), group.streams.end(),
                                        [&](const camera::StreamDescription& stream) { return stream.id == *ids[eye]; });
        if (found == group.streams.end())
        {
            std::string streams;
            for (const camera::StreamDescription& stream : group.streams)
            {
                streams += (streams.empty() ? "'" : ", '") + stream.id + "'";
            }
            return "has no stream '" + *ids[eye] + "'; its streams are " + streams;
        }
        if (!exact_format(found->pixel_format))
        {
            return "has stream '" + found->id + "' in " + format_name(found->pixel_format) +
                   ", which has no exact form here";
        }
        if (found->memory == camera::MemoryKind::DMABUF && found->dmabuf_layout == camera::DmabufLayout::BLOCKS)
        {
            return "has stream '" + found->id +
                   "' in a dmabuf in blocks, which CUDA has no address for; have the camera publish it in rows";
        }
        *eyes[eye] = *found;
        out.streams[eye] = static_cast<std::size_t>(found - group.streams.begin());
    }
    out.description.session_id = std::to_string(group.session_id);
    out.stall_limit = stall_limit(out.description.left.frame_rate);
    return {};
}

// One attempt to subscribe. True when it is settled, with @p out holding the subscription or why there is none, or when
// a stop was requested; false with @p waiting saying why the group is not there yet.
bool subscribe(const std::stop_token& stop, const CameraSource& source, Connection& out, std::string& waiting)
{
    const std::string name = "camera group '" + source.group + "'";
    try
    {
        out.reader = camera::CameraReader::open(source.group, camera::ReaderOptions{ 1, camera::DeliveryOrder::IN_ORDER },
                                                { source.endpoint, source.instance });
    }
    // A camera plugin publishes a camera only once it has opened it, and another plugin may start later.
    catch (const camera::CameraGroupNotPublished& e)
    {
        waiting = e.what();
        return false;
    }
    catch (const std::exception& e)
    {
        out.failure = name + ": " + e.what();
        return true;
    }
    waiting.clear();
    if (const std::string problem = describe(out.reader->group(), source, out); !problem.empty())
    {
        out.reader.reset();
        out.failure = name + " " + problem;
        return true;
    }
    // A stop that came during open() drops the subscription; do not report it.
    if (stop.stop_requested())
    {
        return true;
    }
    isaaccapture::Logger::get(kLoggerName)
        ->info(
            "Subscribed to {}, session {}: left eye '{}'{}, right eye '{}'{}. Both eyes' common-clock time is the "
            "frame set's capture time; each eye's device-clock time is its image's camera SDK timestamp. The group is "
            "described with its first frame set; from then on, no frame set for {} ms fails the input",
            name, out.description.session_id, source.left_stream, staging_note(out.description.left),
            source.right_stream, staging_note(out.description.right), out.stall_limit.count());
    return true;
}

// The connect thread: subscribes, retrying until it is settled or the input stops it, and hands the result over.
void run_connect_thread(std::stop_token stop, CameraSource source, std::shared_ptr<ConnectSlot> slot, int wake)
{
    const int stopped = slot->stopped.get();
    const std::stop_callback on_stop(stop, [stopped] { notify(stopped); });
    Connection connection;
    std::string waiting;
    try
    {
        std::string logged;
        while (!stop.stop_requested() && !subscribe(stop, source, connection, waiting))
        {
            if (waiting != logged)
            {
                isaaccapture::Logger::get(kLoggerName)->info("Waiting for camera group '{}': {}", source.group, waiting);
                logged = waiting;
            }
            pollfd entry{ stopped, POLLIN, 0 };
            ::poll(&entry, 1, static_cast<int>(kRetryPeriod.count()));
        }
    }
    catch (const std::exception& e)
    {
        connection = Connection{};
        connection.failure = "camera group '" + source.group + "': " + e.what();
    }
    // The run's failure at its startup timeout names no cause, so a wait that a stop ends leaves its last reason.
    if (stop.stop_requested() && !waiting.empty() && !connection.reader && connection.failure.empty())
    {
        isaaccapture::Logger::get(kLoggerName)->warn("Stopped waiting for camera group '{}': {}", source.group, waiting);
    }
    // The input stops the thread before it takes the slot's connection, so a connection is never stored after that.
    const std::lock_guard<std::mutex> lock(slot->mutex);
    if (stop.stop_requested())
    {
        return;
    }
    slot->connection = std::move(connection);
    notify(wake);
}

// One stream's image of a frame set with a capture time. Its bytes run from the first row to the last row's pixels: the
// camera plugin's, or for an image on a GPU their copy in @p staging, made before this returns. @p device is the CUDA
// device of an image on a GPU, looked up from the image when unset.
StreamImage stream_image(const camera::ImageView& view,
                         int64_t capture_ns,
                         std::vector<std::byte>& staging,
                         std::optional<camera::CudaDeviceUuid>& device)
{
    const camera::StreamDescription& stream = *view.stream;
    std::span<const std::byte> plane;
    if (stream.on_gpu())
    {
        if (!device)
        {
            device = camera::cuda_device_uuid(view.cuda_device_index);
        }
        camera::copy_from_cuda(*device, staging, view.cuda_plane(0));
        plane = staging;
    }
    else
    {
        plane = view.plane(0);
    }
    StreamImage image;
    image.layout = ImageLayout{ stream.width, stream.height, exact_format(stream.pixel_format).value(),
                                stream.planes[0].stride_bytes };
    image.data = plane.data();
    image.size_bytes = plane.size();
    image.local_common_clock_ns = capture_ns;
    image.raw_device_clock_ns = known_time(view.info.device_time_ns);
    return image;
}

// Reads one stereo pair of one camera group through CameraReader. The wait descriptor is an epoll set of the wake
// eventfd (a hand-over, a freed window, an event already decided), the stall timer, and the reader's descriptor while
// the window has room: the reader's descriptor stays readable on a hang-up, which next() cannot be asked about while
// the window is full. The description is handed out with the group's first frame set, and from then on the stall timer
// runs while the window has room.
class CameraReaderInput final : public ICameraInput
{
public:
    explicit CameraReaderInput(CameraSource source);
    ~CameraReaderInput() override;

    CameraReaderInput(const CameraReaderInput&) = delete;
    CameraReaderInput& operator=(const CameraReaderInput&) = delete;

    bool poll(CameraEvent& out) override;
    void detach() override;

    int wait_fd() const override
    {
        return epoll_.get();
    }

private:
    std::optional<CameraEvent> take(); // The next event, if there is one. Throws on a reader failure.
    // Takes the subscription once it is handed over, or returns why there is none.
    std::optional<CameraEvent> take_connection();
    // The event for a frame set, or none for one that is skipped.
    std::optional<CameraEvent> frame_event(camera::FrameSet frames);
    void watch_reader(bool watch);
    void start_stall_timer(std::chrono::milliseconds after);
    void close_reader() noexcept;
    std::string name() const;

    CameraSource source_;
    std::shared_ptr<Window> window_;
    camera::UniqueFd timer_; // Expires when no frame set came for the stall limit.
    camera::UniqueFd epoll_;
    std::shared_ptr<ConnectSlot> slot_;
    std::optional<camera::CameraReader> reader_;
    std::optional<SourceDescription> description_; // Until the group's first frame set, which it comes with.
    std::array<std::size_t, 2> streams_{};
    // The left and right eyes' CUDA devices, from their first images on a GPU; a reader maps a stream's memory once.
    std::array<std::optional<camera::CudaDeviceUuid>, 2> devices_;
    std::chrono::milliseconds stall_limit_{};
    bool watching_ = false; // The reader's descriptor is in the epoll set.
    std::optional<CameraEvent> next_; // The frame that follows its loss report.
    bool detached_ = false;
    bool ended_ = false; // The last event was taken.
    std::optional<uint64_t> last_capture_; // Of the last frame.
    bool skipping_ = false; // Frame sets without a capture time were skipped since the last frame.
    bool skipping_flagged_ = false; // Frame sets that the camera SDK flags were skipped since the last frame.
    std::optional<uint32_t> generation_; // Of the first frame set.
    std::jthread connector_; // Last, so that it is stopped and joined first.
};

CameraReaderInput::CameraReaderInput(CameraSource source)
    : source_(std::move(source)),
      window_(std::make_shared<Window>()),
      timer_(::timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC | TFD_NONBLOCK)),
      epoll_(::epoll_create1(EPOLL_CLOEXEC)),
      slot_(std::make_shared<ConnectSlot>())
{
    window_->wake.reset(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
    slot_->stopped.reset(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
    if (!window_->wake.valid() || !slot_->stopped.valid() || !timer_.valid() || !epoll_.valid())
    {
        throw std::system_error(errno, std::generic_category(), "camera input descriptors");
    }
    for (const int fd : { window_->wake.get(), timer_.get() })
    {
        epoll_event event{};
        event.events = EPOLLIN;
        if (::epoll_ctl(epoll_.get(), EPOLL_CTL_ADD, fd, &event) != 0)
        {
            throw std::system_error(errno, std::generic_category(), "epoll_ctl");
        }
    }
    connector_ = std::jthread(run_connect_thread, source_, slot_, window_->wake.get());
}

CameraReaderInput::~CameraReaderInput()
{
    // As for a wait in the connect thread: the run's failure at its startup timeout names no cause.
    if (description_ && !ended_)
    {
        isaaccapture::Logger::get(kLoggerName)->warn("Stopped waiting for the first frame set of {}", name());
    }
}

bool CameraReaderInput::poll(CameraEvent& out)
{
    // First, so that a signal after this point leaves the descriptor readable.
    drain(window_->wake.get());
    if (ended_)
    {
        return false;
    }
    std::optional<CameraEvent> event;
    try
    {
        event = take();
    }
    catch (const std::exception& e)
    {
        event = InputFailed{ name() + ": " + e.what() };
    }
    catch (...)
    {
        event = InputFailed{ name() + ": unknown error" };
    }
    if (!event)
    {
        return false;
    }
    if (std::holds_alternative<InputEnded>(*event) || std::holds_alternative<InputFailed>(*event))
    {
        ended_ = true;
        close_reader();
    }
    else if (next_ || detached_)
    {
        // Another event is already decided: the frame behind its loss report, or the end that detach() asked for.
        notify(window_->wake.get());
    }
    out = std::move(*event);
    return true;
}

void CameraReaderInput::detach()
{
    if (detached_ || ended_)
    {
        return;
    }
    detached_ = true;
    close_reader();
    notify(window_->wake.get());
}

std::optional<CameraEvent> CameraReaderInput::take()
{
    if (next_)
    {
        return std::exchange(next_, std::nullopt);
    }
    if (detached_)
    {
        return InputEnded{ true };
    }
    if (!reader_)
    {
        std::optional<CameraEvent> failure = take_connection();
        if (!reader_)
        {
            return failure;
        }
    }
    // Nothing to take while a frame is held.
    if (window_->held)
    {
        return std::nullopt;
    }
    if (!watching_)
    {
        watch_reader(true);
        start_stall_timer(stall_limit_);
    }
    // A skipped frame set gives no event, so the one behind it is read in the same call.
    while (std::optional<camera::FrameSet> frames = reader_->next(std::chrono::milliseconds(0)))
    {
        std::optional<CameraEvent> event = frame_event(std::move(*frames));
        if (description_)
        {
            // The group's first frame set: its event follows the description, and if it was skipped, the stall limit
            // counts from it.
            if (!event)
            {
                start_stall_timer(stall_limit_);
            }
            next_ = std::move(event);
            return std::exchange(description_, std::nullopt);
        }
        if (event)
        {
            return event;
        }
    }
    if (drain(timer_.get()) > 0)
    {
        const char* const sent =
            skipping_ || skipping_flagged_ ? " sent no usable frame set for " : " sent no frame set for ";
        return InputFailed{ name() + sent + std::to_string(stall_limit_.count()) + " ms" +
                            skipped_cause(skipping_, skipping_flagged_) };
    }
    return std::nullopt;
}

std::optional<CameraEvent> CameraReaderInput::take_connection()
{
    std::optional<Connection> connection;
    {
        const std::lock_guard<std::mutex> lock(slot_->mutex);
        connection = std::exchange(slot_->connection, std::nullopt);
    }
    if (!connection)
    {
        return std::nullopt;
    }
    if (!connection->reader)
    {
        return InputFailed{ std::move(connection->failure) };
    }
    reader_ = std::move(connection->reader);
    description_ = std::move(connection->description);
    streams_ = connection->streams;
    stall_limit_ = connection->stall_limit;
    const std::array<const camera::StreamDescription*, 2> eyes{ &description_->left, &description_->right };
    for (std::size_t eye = 0; eye < eyes.size(); ++eye)
    {
        window_->staging[eye].resize(eyes[eye]->on_gpu() ? image_bytes(*eyes[eye]) : 0);
    }
    // No stall timer before the first frame set: a camera plugin serves a group before its camera delivers, and keeps
    // serving it while the camera is away.
    watch_reader(true);
    return std::nullopt;
}

std::optional<CameraEvent> CameraReaderInput::frame_event(camera::FrameSet frames)
{
    if (!generation_)
    {
        generation_ = frames.generation();
    }
    if (frames.generation() != *generation_)
    {
        return InputFailed{ name() + " restarted: generation " + std::to_string(*generation_) + ", then " +
                            std::to_string(frames.generation()) };
    }
    const int64_t capture_ns = frames.timeline().capture_ns;
    const camera::ImageView left_view = frames.image(streams_[0]);
    // The left image's capture number, not the frame set's sequence: its gaps also count captures dropped before
    // publication.
    const uint64_t capture = left_view.info.device_frame_id;
    // A skipped frame set is given back on return and counted in the next frame's loss report. The stall timer is left
    // as it is, so a camera whose frame sets keep lacking a capture time, or keep being flagged, still fails the input.
    if (capture_ns == camera::TIME_UNKNOWN)
    {
        if (!skipping_)
        {
            isaaccapture::Logger::get(kLoggerName)
                ->warn("{}: skipping frame sets without a capture time, from capture number {}", name(), capture);
            skipping_ = true;
        }
        return std::nullopt;
    }
    const camera::ImageView right_view = frames.image(streams_[1]);
    if (((left_view.info.flags | right_view.info.flags) & camera::IMAGE_FLAG_SDK_WARNING) != 0)
    {
        if (!skipping_flagged_)
        {
            isaaccapture::Logger::get(kLoggerName)
                ->warn("{}: skipping frame sets that the camera SDK flags as suspect, from capture number {}", name(),
                       capture);
            skipping_flagged_ = true;
        }
        return std::nullopt;
    }
    skipping_ = false;
    skipping_flagged_ = false;
    const StreamImage left = stream_image(left_view, capture_ns, window_->staging[0], devices_[0]);
    const StreamImage right = stream_image(right_view, capture_ns, window_->staging[1], devices_[1]);
    // Copies leave nothing to read in the frame set, so its slots go back to the camera now; the lease still holds the
    // window, so the copies are not overwritten while the frame is held.
    if (left_view.stream->on_gpu() && right_view.stream->on_gpu())
    {
        frames.release();
    }
    StereoFrame frame(capture, left, right, std::make_shared<Lease>(std::move(frames), window_));
    watch_reader(false);
    start_stall_timer(std::chrono::milliseconds(0));
    const std::optional<uint64_t> previous = std::exchange(last_capture_, capture);
    // A repeat or a decrease is no loss; the frame goes on to PoseProvider's order check.
    if (previous && capture > *previous && capture - *previous > 1)
    {
        next_ = std::move(frame);
        return FrameLoss{ *previous + 1, capture - *previous - 1 };
    }
    return frame;
}

void CameraReaderInput::watch_reader(bool watch)
{
    if (watch == watching_)
    {
        return;
    }
    epoll_event event{};
    event.events = EPOLLIN;
    if (::epoll_ctl(epoll_.get(), watch ? EPOLL_CTL_ADD : EPOLL_CTL_DEL, reader_->descriptor(), &event) != 0)
    {
        throw std::system_error(errno, std::generic_category(), "epoll_ctl");
    }
    watching_ = watch;
}

void CameraReaderInput::start_stall_timer(std::chrono::milliseconds after)
{
    if (set_timer(timer_.get(), after) != 0)
    {
        throw std::system_error(errno, std::generic_category(), "timerfd_settime");
    }
}

void CameraReaderInput::close_reader() noexcept
{
    connector_.request_stop();
    std::optional<Connection> unread; // Handed over but not taken; destroying it unsubscribes.
    {
        const std::lock_guard<std::mutex> lock(slot_->mutex);
        unread = std::exchange(slot_->connection, std::nullopt);
    }
    if (watching_)
    {
        epoll_event event{};
        ::epoll_ctl(epoll_.get(), EPOLL_CTL_DEL, reader_->descriptor(), &event);
        watching_ = false;
    }
    // A held frame whose frame set was not given back keeps the connection open until its release.
    reader_.reset();
    set_timer(timer_.get(), std::chrono::milliseconds(0));
}

std::string CameraReaderInput::name() const
{
    return "camera group '" + source_.group + "'";
}

} // namespace

CameraSource parse_camera_source(std::string_view text)
{
    const auto reject = [&](const std::string& why)
    { return std::invalid_argument("camera source '" + std::string(text) + "' " + why); };
    const std::size_t colon = text.find(':');
    CameraSource source;
    source.group = std::string(text.substr(0, colon));
    if (source.group.empty())
    {
        throw reject("names no camera group");
    }
    if (colon != std::string_view::npos)
    {
        std::string_view options = text.substr(colon + 1);
        for (;;)
        {
            const std::size_t comma = options.find(',');
            const std::string_view option = options.substr(0, comma);
            if (option.empty())
            {
                throw reject("has an empty option");
            }
            const std::size_t equals = option.find('=');
            const std::string key(option.substr(0, equals));
            std::string* field = option_field(source, key);
            if (field == nullptr)
            {
                throw reject("has an unknown option '" + key + "'");
            }
            if (equals == std::string_view::npos || equals + 1 == option.size())
            {
                throw reject("gives option '" + key + "' no value");
            }
            if (!field->empty())
            {
                throw reject("gives option '" + key + "' twice");
            }
            *field = std::string(option.substr(equals + 1));
            if (comma == std::string_view::npos)
            {
                break;
            }
            options = options.substr(comma + 1);
        }
    }
    const char* defaulted = "";
    if (source.left_stream.empty())
    {
        source.left_stream = source.group + "/left";
        defaulted = " (left by default)";
    }
    if (source.right_stream.empty())
    {
        source.right_stream = source.group + "/right";
        defaulted = " (right by default)";
    }
    if (source.left_stream == source.right_stream)
    {
        throw reject("gives the same stream '" + source.left_stream + "' as left and right" + defaulted);
    }
    if (!source.instance.empty() && !source.endpoint.empty())
    {
        throw reject("names the camera plugin by instance or by endpoint, not both");
    }
    if (!source.instance.empty())
    {
        try
        {
            camera::default_endpoint_path(source.instance);
        }
        catch (const std::invalid_argument& e)
        {
            throw reject(std::string("has an instance name the camera interface refuses: ") + e.what());
        }
    }
    return source;
}

std::unique_ptr<ICameraInput> make_camera_reader_input(const std::string& camera_source)
{
    return std::make_unique<CameraReaderInput>(parse_camera_source(camera_source));
}

} // namespace pose_provider
