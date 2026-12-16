// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera/camera_reader.hpp"

#include "inc/camera/cuda_pool.hpp"
#include "inc/camera/dmabuf_pool.hpp"
#include "inc/camera/endpoint_path.hpp"
#include "inc/camera/host_pool.hpp"
#include "inc/camera/imu_ring.hpp"
#include "inc/camera/message_socket.hpp"
#include "inc/camera/messages.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <exception>
#include <iterator>
#include <mutex>
#include <system_error>
#include <utility>
#include <variant>

namespace core::camera
{

namespace
{

// How long the plugin gets to answer the handshake.
constexpr std::chrono::milliseconds ANSWER_TIMEOUT(2000);

// How long each endpoint gets to say what it publishes while a reader looks for its plugin.
// Short, because the endpoints are asked one after another.
constexpr std::chrono::milliseconds PROBE_TIMEOUT(500);

// How long the plugin gets to answer when a frame set that waited is exchanged for the newest.
// The answer is a frame set the plugin already has, so it comes in well under a millisecond.
constexpr std::chrono::milliseconds EXCHANGE_TIMEOUT(20);

struct Received
{
    ProtocolMessage message;
    std::vector<UniqueFd> descriptors;
};

// When a wait of `timeout` ends: the last moment the clock can name, for a timeout that would
// end later than that.
std::chrono::steady_clock::time_point deadline_after(std::chrono::milliseconds timeout)
{
    const auto now = std::chrono::steady_clock::now();
    const auto room =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::time_point::max() - now);
    return timeout < room ? now + timeout : std::chrono::steady_clock::time_point::max();
}

// Waits for one message. Nothing on timeout.
std::optional<Received> receive(MessageSocket& socket, std::span<std::byte> buffer, std::chrono::milliseconds timeout)
{
    ReceivedMessage received = socket.receive(buffer, timeout);
    if (received.status == ReceiveStatus::TIMEOUT)
    {
        return std::nullopt;
    }
    if (received.status == ReceiveStatus::CLOSED)
    {
        throw CameraDisconnected("the camera plugin closed the connection");
    }
    try
    {
        return Received{ decode_message(buffer.first(received.bytes)), std::move(received.descriptors) };
    }
    catch (const ProtocolError& error)
    {
        throw CameraReaderError(std::string("the camera plugin sent something this reader cannot act on: ") +
                                error.what());
    }
}

// Whether a location names a plugin. One that does not leaves the reader to find it.
bool names_a_plugin(const PluginLocation& plugin)
{
    return !plugin.endpoint.empty() || !plugin.instance.empty();
}

// The socket path of the plugin a location names.
std::string endpoint_of(const PluginLocation& plugin)
{
    if (!plugin.endpoint.empty() && !plugin.instance.empty())
    {
        throw CameraReaderError("a camera plugin is named by its endpoint or by its instance, not both");
    }
    try
    {
        return plugin.endpoint.empty() ? default_endpoint_path(plugin.instance) : plugin.endpoint;
    }
    catch (const std::invalid_argument& error)
    {
        throw CameraReaderError(error.what());
    }
}

// No socket file, or nothing serving it: a plugin that is not running, or not yet.
bool not_served(const std::system_error& error)
{
    return error.code() == std::errc::connection_refused || error.code() == std::errc::no_such_file_or_directory;
}

// Connects to the plugin a reader was told to read from, or found.
MessageSocket connect_to(const std::string& endpoint)
{
    try
    {
        return MessageSocket::connect(endpoint);
    }
    catch (const std::system_error& error)
    {
        const std::string message = "no camera plugin answers on '" + endpoint + "': " + error.code().message() +
                                    ". Start the camera plugin for your camera through the plugin manager";
        if (not_served(error))
        {
            throw CameraGroupNotPublished(message);
        }
        throw CameraReaderError(message);
    }
    catch (const std::invalid_argument& error)
    {
        throw CameraReaderError(error.what());
    }
}

// What a handshake brought back: the plugin's answer and the descriptors that came with it.
struct Answer
{
    HandshakeResponse response;
    std::vector<UniqueFd> descriptors;
};

// Sends the reader's first message and waits up to `timeout` for the plugin's answer, which is
// the first message a plugin sends.
Answer shake_hands(MessageSocket& socket,
                   std::span<std::byte> buffer,
                   const std::string& group,
                   const ReaderOptions& options,
                   std::chrono::milliseconds timeout)
{
    MessageEncoder encoder;
    HandshakeRequest request;
    request.reader_name = program_invocation_short_name;
    request.group = group;
    request.options = options;
    if (socket.send(encoder.encode(request)) != SendStatus::SENT)
    {
        throw CameraDisconnected("the camera plugin closed the connection");
    }
    const auto deadline = deadline_after(timeout);
    for (;;)
    {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        std::optional<Received> received = receive(socket, buffer, left);
        if (!received)
        {
            throw CameraReaderError("the camera plugin did not answer the reader's handshake");
        }
        if (std::holds_alternative<std::monostate>(received->message))
        {
            continue; // something a newer plugin sends for information
        }
        auto* response = std::get_if<HandshakeResponse>(&received->message);
        if (response == nullptr)
        {
            throw CameraReaderError("the camera plugin sent something else before it answered the reader's handshake");
        }
        if (!response->error.empty())
        {
            throw CameraReaderError(response->error);
        }
        if (response->protocol_version < OLDEST_PROTOCOL_VERSION || response->protocol_version > PROTOCOL_VERSION)
        {
            throw CameraReaderError("the camera plugin answered in protocol version " +
                                    std::to_string(response->protocol_version) + " and this reader speaks versions " +
                                    std::to_string(OLDEST_PROTOCOL_VERSION) + " to " + std::to_string(PROTOCOL_VERSION));
        }
        return { std::move(*response), std::move(received->descriptors) };
    }
}

// What the plugin on a connection publishes.
std::vector<GroupListing> ask_what_is_published(MessageSocket& socket,
                                                const std::string& endpoint,
                                                std::chrono::milliseconds timeout)
{
    std::vector<std::byte> buffer(MAX_MESSAGE_BYTES);
    std::vector<GroupListing> listing;
    for (GroupEntry& entry : shake_hands(socket, buffer, {}, {}, timeout).response.groups)
    {
        listing.push_back({ std::move(entry.group), std::move(entry.unsupported), endpoint });
    }
    return listing;
}

// Connects to an endpoint found in the user's endpoint directory. Nothing when the connection
// is refused, which is a plugin that is still starting or a socket file left by one that was
// killed, or when the file is gone since the directory was read.
std::optional<MessageSocket> connect_if_served(const std::string& endpoint)
{
    try
    {
        return MessageSocket::connect(endpoint);
    }
    catch (const std::system_error& error)
    {
        if (not_served(error))
        {
            return std::nullopt;
        }
        throw;
    }
}

// What a reader finds when it looks through this user's camera plugins.
struct Found
{
    std::vector<GroupListing> groups; // of every plugin that answered, in the order of the endpoints
    std::vector<std::string> unanswered; // endpoints that did not say what they publish, each with why
};

// Asks each camera endpoint of this user what it publishes, one after another. One that does
// not say, whatever the reason, does not keep a reader from the others.
Found look_through_endpoints()
{
    std::vector<std::string> endpoints;
    try
    {
        endpoints = default_endpoint_paths();
    }
    catch (const std::system_error& error)
    {
        throw CameraReaderError(std::string("cannot look for camera plugins: ") + error.what());
    }
    Found found;
    for (const std::string& endpoint : endpoints)
    {
        try
        {
            std::optional<MessageSocket> socket = connect_if_served(endpoint);
            if (!socket)
            {
                continue;
            }
            std::vector<GroupListing> published = ask_what_is_published(*socket, endpoint, PROBE_TIMEOUT);
            std::move(published.begin(), published.end(), std::back_inserter(found.groups));
        }
        catch (const std::exception& error)
        {
            found.unanswered.push_back("'" + endpoint + "' (" + error.what() + ")");
        }
    }
    return found;
}

std::string joined(const std::vector<std::string>& items, const std::string& separator)
{
    std::string list;
    for (const std::string& item : items)
    {
        list += (list.empty() ? "" : separator) + item;
    }
    return list;
}

// The endpoint of the one camera plugin of this user that publishes a group.
std::string find_endpoint_of(const std::string& group)
{
    const Found found = look_through_endpoints();
    std::vector<std::string> publishers; // the endpoints that publish the group
    std::vector<std::string> published; // what is published at all, and by which endpoint
    for (const GroupListing& listing : found.groups)
    {
        if (listing.group.id == group)
        {
            publishers.push_back(listing.endpoint);
        }
        published.push_back("'" + listing.group.id + "' by '" + listing.endpoint + "'");
    }
    if (publishers.size() == 1)
    {
        return publishers.front();
    }
    if (publishers.size() > 1)
    {
        // Not the first of them: which camera a reader gets must not depend on a file name.
        throw CameraReaderError("camera group '" + group + "' is published by more than one camera plugin, on '" +
                                joined(publishers, "' and '") +
                                "'. Name the plugin to read from by its instance or its endpoint");
    }

    std::string message =
        "no camera plugin with an endpoint in '" + default_endpoint_directory() + "' publishes group '" + group + "'.";
    if (published.empty() && found.unanswered.empty())
    {
        message += " No camera plugin is running there.";
    }
    if (!published.empty())
    {
        message += " Published there: " + joined(published, ", ") + ".";
    }
    if (!found.unanswered.empty())
    {
        message += " Passed over: " + joined(found.unanswered, ", ") + ".";
    }
    throw CameraGroupNotPublished(
        message + " Start the camera plugin for your camera through the plugin manager, for example camera_synthetic");
}

// Asks the plugin a reader was told to read from whether it publishes a group. A refused
// subscription does not say whether the group is missing or something else is wrong.
void require_published(const std::string& endpoint, const std::string& group)
{
    MessageSocket socket = connect_to(endpoint);
    const std::vector<GroupListing> listing = ask_what_is_published(socket, endpoint, ANSWER_TIMEOUT);
    if (std::none_of(
            listing.begin(), listing.end(), [&](const GroupListing& published) { return published.group.id == group; }))
    {
        throw CameraGroupNotPublished("the camera plugin on '" + endpoint + "' publishes no group '" + group + "'");
    }
}

} // namespace

namespace detail
{

// A reader's mapping of one stream's pool, in the kind of memory the stream is in.
struct PoolView
{
    std::optional<HostPoolView> host;
    std::optional<CudaPoolView> cuda;
    std::optional<DmabufPoolView> dmabuf;
};

// A reader's mapping of the ring of its camera's inertial sensor. A frame set keeps it, so
// that its samples can be had after the frame set was given back and its reader is gone.
struct ImuSamples
{
    ImuRingView ring;
};

// Shared by a reader and the frame sets it handed out, so a frame set can be given back after
// its reader is gone.
class ReaderState
{
public:
    explicit ReaderState(MessageSocket connected) : socket(std::move(connected)), buffer(MAX_MESSAGE_BYTES)
    {
    }

    // Called from a FrameSet, possibly on another thread than the one that reads. The send
    // cannot find the plugin's queue full: a reader sends a release for a frame set it holds
    // and a request for the next, and the plugin sends no further frame set before it has
    // taken those, so no more than about two messages per frame set of the window are ever on
    // their way. That is far below what the socket queues.
    void release(std::uint64_t lease_id) noexcept
    {
        try
        {
            const std::lock_guard<std::mutex> lock(m_send_mutex);
            (void)socket.send(m_encoder.encode(ReleaseMessage{ lease_id }));
        }
        catch (const std::exception&)
        {
            // The plugin is gone or will drop this reader; either way it takes the frame set back.
        }
    }

    // Asks the plugin to hold the newest frame set after the last one this reader took. A
    // request the plugin has no room for is not open, and the next call asks again.
    void ask()
    {
        const std::lock_guard<std::mutex> lock(m_send_mutex);
        const SendStatus status = socket.send(m_encoder.encode(AcquireMessage{ last_taken }));
        if (status == SendStatus::CLOSED)
        {
            throw CameraDisconnected("the camera plugin closed the connection");
        }
        asked = status == SendStatus::SENT;
    }

    // The next frame event from the socket; nothing on timeout.
    std::optional<FrameEvent> take(std::chrono::milliseconds timeout)
    {
        const auto deadline = deadline_after(timeout);
        for (;;)
        {
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            const std::optional<Received> received = receive(socket, buffer, left);
            if (!received)
            {
                return std::nullopt;
            }
            if (const auto* event = std::get_if<FrameEvent>(&received->message))
            {
                return *event;
            }
            if (!std::holds_alternative<std::monostate>(received->message))
            {
                throw CameraReaderError("the camera plugin sent a message only a reader sends");
            }
            // Something a newer plugin sends for information; keep waiting.
        }
    }

    // The newest frame set, for a newest-order reader.
    std::optional<FrameEvent> take_newest(std::chrono::milliseconds timeout)
    {
        auto deadline = deadline_after(timeout);
        if (asked)
        {
            // An earlier call asked and stopped waiting. A frame set that arrived for it since
            // was held at that time, and whether it is still the newest only the plugin knows:
            // give it back and ask again. The answer exists already, so it comes at once.
            if (const std::optional<FrameEvent> waited = take(std::chrono::milliseconds(0)))
            {
                release(waited->lease_id);
                asked = false;
                deadline = std::max(deadline, std::chrono::steady_clock::now() + EXCHANGE_TIMEOUT);
            }
        }
        if (!asked)
        {
            ask();
        }
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        const std::optional<FrameEvent> event = take(left);
        if (event)
        {
            asked = false;
        }
        return event; // nothing: the request stays open, and its answer is taken by a later call
    }

    // A frame set that names a slot the pools do not have cannot be read safely.
    void check(const FrameEvent& event) const
    {
        bool fits = event.image_count == group.streams.size();
        for (std::size_t i = 0; fits && i < event.image_count; ++i)
        {
            fits = event.images[i].slot < group.streams[i].slot_count;
        }
        if (!fits)
        {
            throw CameraReaderError("the camera plugin sent a frame set that does not match group '" + group.id + "'");
        }
    }

    MessageSocket socket;
    GroupDescription group;
    ReaderOptions options;
    std::vector<PoolView> pools; // one per stream
    std::shared_ptr<const ImuSamples> imu; // empty for a camera without an inertial sensor
    std::atomic<std::uint32_t> held{ 0 }; // frame sets handed out and not yet given back

    // The reading thread only.
    std::vector<std::byte> buffer;
    bool asked = false; // the plugin owes this reader a frame set
    std::uint64_t last_taken = 0; // the sequence of the last frame set handed out; 0 for none
    std::optional<std::uint64_t> imu_taken; // where the samples of the last frame set handed out ended

private:
    std::mutex m_send_mutex; // guards the encoder and sending on the socket
    MessageEncoder m_encoder;
};

} // namespace detail

std::span<const std::byte> ImageView::plane(std::uint32_t index) const
{
    if (stream == nullptr || index >= stream->plane_count)
    {
        throw std::out_of_range("the image has no plane " + std::to_string(index));
    }
    if (stream->on_gpu())
    {
        throw std::logic_error("the image is on a GPU: cuda_plane() says where a plane is on the device");
    }
    const PlaneSize size = plane_size_of(stream->pixel_format, stream->width, stream->height, index);
    const std::uint64_t offset = stream->planes[index].offset_bytes;
    const std::uint64_t bytes = stream->planes[index].stride_bytes * (size.rows - 1) + size.row_bytes;
    if (size.rows == 0 || offset + bytes > data.size())
    {
        throw std::out_of_range("plane " + std::to_string(index) + " does not lie inside the image's slot");
    }
    return data.subspan(offset, bytes);
}

CudaAddress ImageView::cuda_plane(std::uint32_t index) const
{
    if (stream == nullptr || index >= stream->plane_count)
    {
        throw std::out_of_range("the image has no plane " + std::to_string(index));
    }
    if (!stream->on_gpu())
    {
        throw std::logic_error("the image is in host memory: plane() gives the bytes of a plane");
    }
    if (stream->memory == MemoryKind::DMABUF && stream->dmabuf_layout == DmabufLayout::BLOCKS)
    {
        throw std::logic_error(
            "the image is in a dmabuf in blocks, which CUDA has no address for: its "
            "buffer (dmabuf) goes to the board's encoder or image hardware");
    }
    return cuda_planes[index];
}

FrameSet::FrameSet(std::shared_ptr<detail::ReaderState> state, const FrameEvent& event, std::uint64_t imu_begin)
    : m_state(std::move(state)), m_event(event), m_imu(m_state->imu), m_imu_begin(imu_begin)
{
    ++m_state->held;
}

FrameSet::FrameSet(FrameSet&& other) noexcept
    : m_state(std::move(other.m_state)),
      m_event(other.m_event),
      m_imu(std::move(other.m_imu)),
      m_imu_begin(other.m_imu_begin)
{
}

FrameSet& FrameSet::operator=(FrameSet&& other) noexcept
{
    if (this != &other)
    {
        release();
        m_state = std::move(other.m_state);
        m_event = other.m_event;
        m_imu = std::move(other.m_imu);
        m_imu_begin = other.m_imu_begin;
    }
    return *this;
}

FrameSet::~FrameSet()
{
    release();
}

ImageView FrameSet::image(std::size_t stream) const
{
    if (!m_state)
    {
        throw std::logic_error("the frame set was given back");
    }
    if (stream >= m_event.image_count)
    {
        throw std::out_of_range("the frame set has no image " + std::to_string(stream));
    }
    const StreamDescription& description = m_state->group.streams[stream];
    const ImageInfo& info = m_event.images[stream];
    const detail::PoolView& pool = m_state->pools[stream];
    if (pool.cuda)
    {
        // A CUDA pool maps a slot as one range, so a plane is at its offset in the slot.
        ImageView view{ &description, info, {}, {}, pool.cuda->device_index() };
        const CudaAddress slot = pool.cuda->slot(info.slot);
        for (std::uint32_t plane = 0; plane < description.plane_count; ++plane)
        {
            view.cuda_planes[plane] = slot + description.planes[plane].offset_bytes;
        }
        return view;
    }
    if (pool.dmabuf)
    {
        ImageView view{ &description, info, {}, {}, pool.dmabuf->device_index(), pool.dmabuf->descriptor(info.slot) };
        for (std::uint32_t plane = 0;
             description.dmabuf_layout == DmabufLayout::ROWS && plane < description.plane_count; ++plane)
        {
            view.cuda_planes[plane] = pool.dmabuf->cuda_plane(info.slot, plane);
        }
        return view;
    }
    const std::span<const std::byte> slot = pool.host->slot(info.slot);
    return { &description, info, slot, {}, 0 };
}

std::vector<ImuSample> FrameSet::imu() const
{
    return m_imu ? m_imu->ring.read(m_imu_begin, m_event.imu_count) : std::vector<ImuSample>();
}

void FrameSet::release() noexcept
{
    if (m_state)
    {
        m_state->release(m_event.lease_id);
        --m_state->held;
        m_state.reset();
    }
}

std::vector<GroupListing> CameraReader::list(const PluginLocation& plugin)
{
    if (!names_a_plugin(plugin))
    {
        return look_through_endpoints().groups;
    }
    const std::string endpoint = endpoint_of(plugin);
    try
    {
        MessageSocket socket = connect_to(endpoint);
        return ask_what_is_published(socket, endpoint, ANSWER_TIMEOUT);
    }
    catch (const CameraGroupNotPublished& error)
    {
        // open()'s caller opens again on that type; a listing names no group to wait for.
        throw CameraReaderError(error.what());
    }
}

CameraReader CameraReader::open(const std::string& group, const ReaderOptions& options, const PluginLocation& plugin)
{
    if (group.empty())
    {
        throw CameraReaderError("a camera reader is opened for a group; list() says which there are");
    }
    const bool named = names_a_plugin(plugin);
    const std::string endpoint = named ? endpoint_of(plugin) : find_endpoint_of(group);
    if (named)
    {
        require_published(endpoint, group);
    }
    auto state = std::make_shared<detail::ReaderState>(connect_to(endpoint));
    Answer answer = shake_hands(state->socket, state->buffer, group, options, ANSWER_TIMEOUT);

    // The answer comes from another process: it has to be the group that was asked for, in a
    // form this build reads, described in a way that keeps every view inside its pool.
    if (answer.response.groups.size() != 1)
    {
        throw CameraReaderError("the camera plugin answered the request for group '" + group + "' with " +
                                std::to_string(answer.response.groups.size()) + " groups");
    }
    GroupEntry& entry = answer.response.groups.front();
    if (entry.group.id != group)
    {
        throw CameraReaderError("the camera plugin answered the request for group '" + group + "' with group '" +
                                entry.group.id + "'");
    }
    if (!entry.unsupported.empty())
    {
        throw CameraReaderError("camera group '" + group + "' cannot be read by this build: " + entry.unsupported);
    }
    if (const std::string problem = problem_with(entry.group); !problem.empty())
    {
        throw CameraReaderError("the camera plugin described group '" + group +
                                "' in a way that cannot be read: " + problem);
    }
    // A plugin that speaks this build's version sends the ring of the camera's inertial
    // sensor after the pools; an older one knows of no such sensor.
    const bool with_imu = entry.group.imu.has_value() && answer.response.protocol_version >= IMU_PROTOCOL_VERSION;
    std::size_t expected = with_imu ? 1 : 0;
    for (const StreamDescription& stream : entry.group.streams)
    {
        expected += stream.descriptor_count();
    }
    if (answer.descriptors.size() != expected)
    {
        throw CameraReaderError("the camera plugin did not send group '" + group +
                                "' with the memory of each stream, and the ring of its inertial sensor if it has one");
    }
    if (!with_imu)
    {
        entry.group.imu.reset();
    }
    state->group = std::move(entry.group);
    state->options = { options.window, resolved_order(options) };
    try
    {
        // The descriptors come in stream order, as many as each stream's memory has.
        auto next = answer.descriptors.begin();
        for (const StreamDescription& stream : state->group.streams)
        {
            detail::PoolView pool;
            if (stream.memory == MemoryKind::CUDA)
            {
                pool.cuda.emplace(std::move(*next), stream.cuda_device, stream.slot_count, stream.slot_bytes);
            }
            else if (stream.memory == MemoryKind::DMABUF)
            {
                pool.dmabuf.emplace(std::vector<UniqueFd>(std::make_move_iterator(next),
                                                          std::make_move_iterator(next + stream.slot_count)),
                                    stream);
            }
            else
            {
                pool.host.emplace(std::move(*next), stream.slot_count, stream.slot_bytes);
            }
            next += stream.descriptor_count();
            state->pools.push_back(std::move(pool));
        }
        if (state->group.imu)
        {
            state->imu = std::make_shared<const detail::ImuSamples>(
                detail::ImuSamples{ ImuRingView(std::move(*next), state->group.imu->capacity) });
        }
    }
    catch (const std::exception& error)
    {
        throw CameraReaderError("cannot map the pools of '" + group + "': " + error.what());
    }
    return CameraReader(std::move(state));
}

CameraReader::CameraReader(std::shared_ptr<detail::ReaderState> state) : m_state(std::move(state))
{
}

CameraReader::CameraReader(CameraReader&& other) noexcept = default;
CameraReader& CameraReader::operator=(CameraReader&& other) noexcept = default;
CameraReader::~CameraReader() = default;

const GroupDescription& CameraReader::group() const
{
    return m_state->group;
}

std::vector<ImuSample> CameraReader::imu(std::uint64_t from) const
{
    const std::shared_ptr<const detail::ImuSamples>& imu = m_state->imu;
    return imu ? imu->ring.read(from, imu->ring.written()) : std::vector<ImuSample>();
}

std::optional<FrameSet> CameraReader::next(std::chrono::milliseconds timeout)
{
    detail::ReaderState& state = *m_state;
    if (state.held >= state.options.window)
    {
        throw CameraWindowExhausted("this camera reader holds " + std::to_string(state.held.load()) +
                                    " frame set(s), which is its whole window: give one back before asking for " +
                                    "the next, or open the reader with a larger window");
    }
    const std::optional<FrameEvent> event =
        state.options.order == DeliveryOrder::NEWEST ? state.take_newest(timeout) : state.take(timeout);
    if (!event)
    {
        return std::nullopt;
    }
    try
    {
        state.check(*event);
    }
    catch (const CameraReaderError&)
    {
        state.release(event->lease_id);
        throw;
    }
    state.last_taken = event->sequence;
    // The samples that go with a frame set are those since the one before. A plugin's count
    // is not trusted to go forward.
    const std::uint64_t imu_begin = std::min(state.imu_taken.value_or(event->imu_count), event->imu_count);
    state.imu_taken = event->imu_count;
    return FrameSet(m_state, *event, imu_begin);
}

int CameraReader::descriptor() const
{
    return m_state->socket.descriptor();
}

} // namespace core::camera
