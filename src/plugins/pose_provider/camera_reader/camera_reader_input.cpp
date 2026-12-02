// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/pose_camera_reader/camera_reader_input.hpp"

#include <camera/camera_reader.hpp>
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

// No frame set for this many frame periods of the left stream, within these limits, fails the input. The upper limit
// only keeps the arithmetic finite for a near-zero rate.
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

// One frame set handed out as a StereoFrame. Its end gives the frame set back and frees the window.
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

// The exact form of a camera pixel format here, or nullopt.
std::optional<PixelFormat> exact_format(camera::PixelFormat format)
{
    switch (format)
    {
    case camera::PixelFormat::GRAY8:
        return PixelFormat::Gray8;
    case camera::PixelFormat::RGBA8:
        return PixelFormat::RGBA8;
    case camera::PixelFormat::BGRA8:
    case camera::PixelFormat::NV12:
        break;
    }
    return std::nullopt;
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
    }
    return "an unknown format";
}

Shutter shutter_of(camera::Shutter shutter)
{
    switch (shutter)
    {
    case camera::Shutter::GLOBAL:
        return Shutter::Global;
    case camera::Shutter::ROLLING:
        return Shutter::Rolling;
    case camera::Shutter::UNKNOWN:
        break;
    }
    return Shutter::Unknown;
}

// The timed event of the moment that a frame set's capture time marks.
TimedEvent timed_event_of(camera::CaptureMoment moment)
{
    switch (moment)
    {
    case camera::CaptureMoment::EXPOSURE_START:
        return TimedEvent::ExposureStart;
    case camera::CaptureMoment::EXPOSURE_MIDDLE:
        return TimedEvent::ExposureMidpoint;
    case camera::CaptureMoment::EXPOSURE_END:
        return TimedEvent::ExposureEnd;
    case camera::CaptureMoment::READOUT_END:
        return TimedEvent::FrameEnd;
    case camera::CaptureMoment::UNKNOWN:
        break;
    }
    return TimedEvent::Unknown;
}

// The camera interface marks an unknown time with TIME_UNKNOWN; every other value, 0 included, is a time.
std::optional<int64_t> known_time(int64_t ns)
{
    return ns == camera::TIME_UNKNOWN ? std::nullopt : std::optional<int64_t>(ns);
}

// kStallPeriods frame periods of the left stream, clamped to [kMinStall, kMaxStall]; kMinStall for an unknown rate.
std::chrono::milliseconds stall_limit(const std::optional<double>& rate_hz)
{
    if (!rate_hz)
    {
        return kMinStall;
    }
    const double ms = std::clamp(kStallPeriods * 1'000.0 / *rate_hz, static_cast<double>(kMinStall.count()),
                                 static_cast<double>(kMaxStall.count()));
    return std::chrono::milliseconds(std::llround(ms));
}

// "camera group '<id>' on '<endpoint>'".
std::string group_name(const std::string& group, const std::string& endpoint)
{
    return "camera group '" + group + "' on '" + endpoint + "'";
}

// The model of OpenCV's first @p count coefficients, or nullopt for a count that is none of its forms.
std::optional<DistortionModel> opencv_model(std::size_t count)
{
    switch (count)
    {
    case 4: // k1, k2, p1, p2: RadTan5 with k3 = 0.
    case 5:
        return DistortionModel::RadTan5;
    case 8:
        return DistortionModel::Rational8;
    case 12:
        return DistortionModel::ThinPrism12;
    case 14:
        return DistortionModel::Tilted14;
    default:
        return std::nullopt;
    }
}

// Fills @p out's lens and pose in the rig from @p stream's, or returns why the lens has no exact form here. The camera
// interface's pose maps the stream's optical frame into the camera's reference frame, which is T_rig_camera.
std::string describe_geometry(const camera::StreamDescription& stream, StreamDescription& out)
{
    if (stream.pose)
    {
        out.T_rig_camera = Transform{ stream.pose->position, stream.pose->orientation };
    }
    if (!stream.intrinsics)
    {
        return {};
    }
    const camera::Intrinsics& lens = *stream.intrinsics;
    Intrinsics intrinsics{ lens.fx, lens.fy, lens.cx, lens.cy, DistortionModel::None, {} };
    switch (lens.distortion_model)
    {
    case camera::DistortionModel::NONE:
        break;
    case camera::DistortionModel::OPENCV:
    {
        const std::optional<DistortionModel> model = opencv_model(lens.distortion.size());
        if (!model)
        {
            return "has stream '" + stream.id + "' with " + std::to_string(lens.distortion.size()) +
                   " OpenCV distortion coefficients, which have no exact form here";
        }
        intrinsics.distortion = *model;
        intrinsics.coefficients = lens.distortion;
        intrinsics.coefficients.resize(coefficient_count(*model), 0.0);
        break;
    }
    case camera::DistortionModel::FISHEYE:
        return "has stream '" + stream.id + "' with OpenCV's fisheye lens model, which has no form here";
    case camera::DistortionModel::UNKNOWN:
        return "has stream '" + stream.id + "' with a lens model that the camera interface does not name";
    }
    out.intrinsics = std::move(intrinsics);
    return {};
}

// Fills @p out's description and stream places for the configured pair of @p group, or returns why it cannot be read
// here. The source declares no backend or device, so those stay absent.
std::string describe(const camera::GroupDescription& group, const CameraSource& source, Connection& out)
{
    out.description = SourceDescription{};
    const std::array<const std::string*, 2> ids{ &source.left_stream, &source.right_stream };
    const std::array<StreamDescription*, 2> eyes{ &out.description.left, &out.description.right };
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
        if (found->on_gpu())
        {
            return "has stream '" + found->id +
                   "' outside host memory; have the camera plugin publish it there, with memory=host in its camera's "
                   "options";
        }
        const std::optional<PixelFormat> format = exact_format(found->pixel_format);
        if (!format)
        {
            return "has stream '" + found->id + "' in " + format_name(found->pixel_format) +
                   ", which has no exact form here";
        }
        StreamDescription& described = *eyes[eye];
        described.stream_id = found->id;
        described.width = found->width;
        described.height = found->height;
        described.format = *format;
        if (found->frame_rate > 0.0)
        {
            described.rate_hz = found->frame_rate;
        }
        described.shutter = shutter_of(found->shutter);
        described.timed_event = timed_event_of(found->capture_moment);
        if (const std::string problem = describe_geometry(*found, described); !problem.empty())
        {
            return problem;
        }
        out.streams[eye] = static_cast<std::size_t>(found - group.streams.begin());
    }
    out.description.session_id = std::to_string(group.session_id);
    out.stall_limit = stall_limit(out.description.left.rate_hz);
    return {};
}

// One attempt to subscribe. True when it is settled, with @p out holding the subscription or why there is none, or when
// a stop was requested; false with @p waiting saying why the source is missing. Every failure to list is a missing
// source.
bool subscribe(const std::stop_token& stop, const CameraSource& source, Connection& out, std::string& waiting)
{
    const camera::PluginLocation location{ source.endpoint, source.instance };
    std::vector<camera::GroupListing> listing;
    try
    {
        listing = camera::CameraReader::list(location);
    }
    catch (const std::exception& e)
    {
        waiting = e.what();
        return false;
    }
    std::vector<const camera::GroupListing*> matches;
    std::string published;
    for (const camera::GroupListing& entry : listing)
    {
        if (entry.group.id == source.group)
        {
            matches.push_back(&entry);
        }
        published += (published.empty() ? "'" : ", '") + entry.group.id + "' on '" + entry.endpoint + "'";
    }
    // A camera plugin lists a camera only once it has opened it, and another plugin may start later, so a group that no
    // plugin lists is waited for, whether a plugin is named or not.
    if (matches.empty())
    {
        waiting = "no camera plugin publishes camera group '" + source.group +
                  "'; published: " + (published.empty() ? std::string("nothing") : published);
        return false;
    }
    waiting.clear();
    if (matches.size() > 1)
    {
        out.failure = "camera group '" + source.group + "' is published by more than one camera plugin: " + published +
                      ". Name one with instance= or endpoint=";
        return true;
    }
    const camera::GroupListing& found = *matches.front();
    const std::string name = group_name(source.group, found.endpoint);
    if (!found.unsupported.empty())
    {
        out.failure = name + " cannot be read by this build: " + found.unsupported;
        return true;
    }
    // Checked before opening, which would map every stream's pool.
    if (const std::string problem = describe(found.group, source, out); !problem.empty())
    {
        out.failure = name + " " + problem;
        return true;
    }
    // So that destruction waits for one call of the camera interface, not two.
    if (stop.stop_requested())
    {
        return true;
    }
    try
    {
        out.reader = camera::CameraReader::open(
            source.group, camera::ReaderOptions{ 1, camera::DeliveryOrder::IN_ORDER }, { found.endpoint, {} });
    }
    catch (const std::exception& e)
    {
        out.failure = name + ": " + e.what();
        return true;
    }
    // The description and the stream places come from the group the frames follow, which the plugin may have changed
    // since it was listed.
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
            "Subscribed to {}, session {}: left eye '{}', right eye '{}'. Both eyes' common-clock time is the frame "
            "set's capture time; each eye's device-clock time is its image's camera SDK timestamp. From here on, no "
            "frame set for {} ms fails the input",
            name, out.description.session_id, source.left_stream, source.right_stream, out.stall_limit.count());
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

// One stream's image of a frame set.
StreamImage stream_image(const camera::ImageView& view, int64_t capture_ns)
{
    const camera::StreamDescription& stream = *view.stream;
    const camera::PlaneLayout& plane = stream.planes[0];
    StreamImage image;
    image.layout =
        ImageLayout{ stream.width, stream.height, exact_format(stream.pixel_format).value(), plane.stride_bytes };
    image.data = view.data.data() + plane.offset_bytes;
    image.size_bytes = view.data.size() - plane.offset_bytes;
    image.local_common_clock_ns = known_time(capture_ns);
    image.raw_device_clock_ns = known_time(view.info.device_time_ns);
    return image;
}

// Reads one stereo pair of one camera group through CameraReader. The wait descriptor is an epoll set of the wake
// eventfd (a hand-over, a freed window, an event already decided), the stall timer, and the reader's descriptor while
// the window has room: the reader's descriptor stays readable on a hang-up, which next() cannot be asked about while
// the window is full. The stall timer runs only while the window has room.
class CameraReaderInput final : public ICameraInput
{
public:
    explicit CameraReaderInput(CameraSource source);

    bool poll(CameraEvent& out) override;
    void detach() override;

    int wait_fd() const override
    {
        return epoll_.get();
    }

private:
    std::optional<CameraEvent> take(); // The next event, if there is one. Throws on a reader failure.
    std::optional<CameraEvent> take_connection();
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
    std::array<std::size_t, 2> streams_{};
    std::chrono::milliseconds stall_limit_{};
    bool watching_ = false; // The reader's descriptor is in the epoll set.
    std::optional<CameraEvent> next_; // The frame that follows its loss report.
    bool detached_ = false;
    bool ended_ = false; // The last event was taken.
    std::optional<uint64_t> last_capture_; // Of the last frame.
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
        return take_connection();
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
    if (std::optional<camera::FrameSet> frames = reader_->next(std::chrono::milliseconds(0)))
    {
        return frame_event(std::move(*frames));
    }
    if (drain(timer_.get()) > 0)
    {
        return InputFailed{ name() + " sent no frame set for " + std::to_string(stall_limit_.count()) + " ms" };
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
    streams_ = connection->streams;
    stall_limit_ = connection->stall_limit;
    watch_reader(true);
    start_stall_timer(stall_limit_);
    return std::move(connection->description);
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
    const StreamImage left = stream_image(left_view, capture_ns);
    const StreamImage right = stream_image(frames.image(streams_[1]), capture_ns);
    // The left image's capture number, not the frame set's sequence: its gaps also count captures dropped before
    // publication.
    const uint64_t capture = left_view.info.device_frame_id;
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
    // A frame still held keeps the connection open until its release.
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
