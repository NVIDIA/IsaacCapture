// SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/omniglove_plugin/omniglove_plugin.hpp"

#include <omniglove/omniglove.h>
#include <oxr_utils/math.hpp>
#include <oxr_utils/os_time.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace plugins::omniglove
{

namespace
{

constexpr auto kSourceTimeout = std::chrono::milliseconds(200);
constexpr int64_t kStaleThresholdNs = std::chrono::duration_cast<std::chrono::nanoseconds>(kSourceTimeout).count();
constexpr uint32_t kCallbackQueueCapacity = 64;
constexpr XrSpaceLocationFlags kTrackedFlags =
    XR_SPACE_LOCATION_POSITION_TRACKED_BIT | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;

const char* hand_name(bool is_left)
{
    return is_left ? "left" : "right";
}

SdkSession create_sdk_session(const std::shared_ptr<spdlog::logger>& logger)
{
    // Accept any SDK ABI version when its header and runtime agree. A new ABI
    // number is not itself an incompatibility; required API changes fail build.
    const uint32_t runtime_abi = omniglove_abi_version();
    if (runtime_abi != OMNIGLOVE_ABI_VERSION)
    {
        throw std::runtime_error("Omniglove header/runtime ABI mismatch: header=" +
                                 std::to_string(OMNIGLOVE_ABI_VERSION) + " runtime=" + std::to_string(runtime_abi));
    }
    logger->info(
        "Omniglove ABI {}.{}.{}", (runtime_abi >> 16U) & 0xffU, (runtime_abi >> 8U) & 0xffU, runtime_abi & 0xffU);

    omniglove_session_t* session = nullptr;
    omniglove_init_report_t* report = nullptr;
    const omniglove_error_t error = omniglove_initialize(nullptr, &session, &report);
    SdkSession owned_session(session);
    const std::unique_ptr<omniglove_init_report_t, decltype(&omniglove_init_report_destroy)> owned_report(
        report, &omniglove_init_report_destroy);

    if (report != nullptr)
    {
        const size_t size = omniglove_init_report_message(report, nullptr, 0);
        if (size > 1)
        {
            std::vector<char> message(size);
            omniglove_init_report_message(report, message.data(), message.size());
            logger->info("SDK discovery: {}", message.data());
        }
    }

    if (error != OMNIGLOVE_ERROR_NONE || session == nullptr)
    {
        throw std::runtime_error(std::string("omniglove_initialize failed: ") + omniglove_error_name(error));
    }
    return owned_session;
}

} // namespace

void SdkSessionDeleter::operator()(omniglove_session_t* session) const noexcept
{
    omniglove_session_destroy(session);
}

OmniglovePlugin::OmniglovePlugin(const std::string& plugin_root_id)
{
    m_logger->info("initializing with root {}", plugin_root_id);

    plugin_utils::WristSourceConfig wrist_config;
    wrist_config.mode =
        plugin_utils::wrist_source_mode_from_env("OMNIGLOVE_WRIST_SOURCE", plugin_utils::WristSourceMode::HandTracking);
    if (wrist_config.mode != plugin_utils::WristSourceMode::HandTracking)
    {
        wrist_config.left_aim_to_wrist = plugin_utils::pose_from_env("OMNIGLOVE_AIM_TO_WRIST_LEFT");
        wrist_config.right_aim_to_wrist = plugin_utils::pose_from_env("OMNIGLOVE_AIM_TO_WRIST_RIGHT");
    }
    m_logger->info("wrist source {}", plugin_utils::to_string(wrist_config.mode));
    for (bool is_left : { true, false })
    {
        const char* path = std::getenv(is_left ? "OMNIGLOVE_TACTILE_LEFT_CONFIG" : "OMNIGLOVE_TACTILE_RIGHT_CONFIG");
        if (path != nullptr && *path != '\0')
        {
            auto& hand = hand_state(is_left);
            hand.tactile_requested = true;
            try
            {
                hand.tactile = std::make_unique<TactileSource>(TactileConfig::load(path, is_left), is_left,
                                                               std::string("/glove/omniglove_") + hand_name(is_left),
                                                               m_collection_creation_mutex);
            }
            catch (const std::exception& error)
            {
                m_logger->error("{} tactile configuration rejected: {}", hand_name(is_left), error.what());
            }
        }
    }
    m_sdk_session = create_sdk_session(m_logger);
    const auto wrist_requirements = plugin_utils::WristPoseSource::collect_requirements(wrist_config.mode);

    auto extensions = core::DeviceIOSession::get_required_extensions(wrist_requirements.trackers);
    extensions.push_back(XR_NVX1_DEVICE_INTERFACE_BASE_EXTENSION_NAME);
    extensions.insert(extensions.end(), wrist_requirements.extensions.begin(), wrist_requirements.extensions.end());

    // Status and tactile both publish through the OpenXR schema channel.
    const auto status_extensions = plugin_utils::PluginDeviceStatusPublisher::get_required_extensions();
    extensions.insert(extensions.end(), status_extensions.begin(), status_extensions.end());
    std::sort(extensions.begin(), extensions.end());
    extensions.erase(std::unique(extensions.begin(), extensions.end()), extensions.end());
    m_session = std::make_unique<core::OpenXRSession>("Omniglove", extensions);
    const auto handles = m_session->get_handles();
    m_deviceio_session = core::DeviceIOSession::run(wrist_requirements.trackers, handles);
    m_wrist_source = std::make_unique<plugin_utils::WristPoseSource>(
        wrist_config, handles, m_deviceio_session.get(), wrist_requirements.controller_tracker);
    m_time_converter.emplace(handles);
    m_status_publisher.emplace(handles, plugin_root_id);

    start_device_streams();
    m_logger->info(
        "initialized with {} glove stream(s)",
        std::count_if(m_hands.begin(), m_hands.end(), [](const auto& hand) { return hand.stream.has_value(); }));
    // A synchronous BONE read on one device must not stall the other publisher.
    for (size_t i = 0; i < m_hands.size(); ++i)
    {
        auto& hand = m_hands[i];
        if (hand.tactile_started)
        {
            m_tactile_workers[i] = std::jthread([&hand, handles](std::stop_token stop)
                                                { hand.tactile->run(stop, handles, hand.device, kSourceInterval); });
        }
    }
}

OmniglovePlugin::~OmniglovePlugin()
{
    for (auto& worker : m_tactile_workers)
    {
        worker.request_stop();
    }
    for (auto& worker : m_tactile_workers)
    {
        if (worker.joinable())
        {
            worker.join();
        }
    }
    m_sdk_session.reset();
}

void OmniglovePlugin::start_device_streams()
{
    const size_t count = omniglove_session_device_count(m_sdk_session.get());

    for (size_t index = 0; index < count; ++index)
    {
        omniglove_device_t* device = omniglove_session_device_at(m_sdk_session.get(), index);
        if (device == nullptr)
        {
            throw std::runtime_error("SDK returned a null glove for valid index " + std::to_string(index));
        }
        const omniglove_hand_t hand = omniglove_device_hand(device);
        if (hand == OMNIGLOVE_HAND_UNKNOWN)
        {
            m_logger->warn("ignoring glove {} because its hand side is unknown", index);
            continue;
        }
        const bool is_left = hand == OMNIGLOVE_HAND_LEFT;
        auto& hand_state = this->hand_state(is_left);
        if (hand_state.stream)
        {
            m_logger->warn("ignoring a second {} glove", hand_name(is_left));
            continue;
        }

        // Own the callback context before starting the stream, including failure cleanup.
        hand_state.stream.emplace(StreamContext{ this, is_left });
        hand_state.device = device;

        omniglove_stream_config_t config{};
        config.struct_size = sizeof(config);
        config.kind = OMNIGLOVE_STREAM_POST_DATA;
        config.stream_mode = OMNIGLOVE_STREAM_MODE_DEFAULT;
        config.output_mode = OMNIGLOVE_STREAM_OUTPUT_DIRECT;
        config.source_interval_ms = static_cast<uint32_t>(kSourceInterval.count());
        config.source_timeout_ms = static_cast<uint32_t>(kSourceTimeout.count());
        config.callback = &OmniglovePlugin::stream_callback;
        config.callback_user_data = &*hand_state.stream;
        config.callback_queue_capacity = kCallbackQueueCapacity;

        const auto configure_error = omniglove_device_stream_configure(device, &config);
        if (configure_error != OMNIGLOVE_STREAM_ERROR_NONE)
        {
            throw std::runtime_error(std::string("could not configure ") + hand_name(is_left) +
                                     " POST_DATA stream: " + std::to_string(static_cast<unsigned>(configure_error)));
        }
        const auto start_error = omniglove_device_stream_start(device, OMNIGLOVE_STREAM_POST_DATA);
        if (start_error != OMNIGLOVE_STREAM_ERROR_NONE)
        {
            throw std::runtime_error(std::string("could not start ") + hand_name(is_left) +
                                     " POST_DATA stream: " + std::to_string(static_cast<unsigned>(start_error)));
        }
        if (hand_state.tactile)
        {
            config.kind = OMNIGLOVE_STREAM_POSE_DATA;
            config.pose_components = OMNIGLOVE_POSE_COMPONENT_TACTILE;
            config.callback = &TactileSource::stream_callback;
            config.callback_user_data = hand_state.tactile.get();
            auto error = omniglove_device_stream_configure(device, &config);
            if (error == OMNIGLOVE_STREAM_ERROR_NONE)
            {
                error = omniglove_device_stream_start(device, config.kind);
            }
            hand_state.tactile_started = error == OMNIGLOVE_STREAM_ERROR_NONE;
            if (!hand_state.tactile_started)
            {
                m_logger->error(
                    "could not start {} tactile stream: {}", hand_name(is_left), static_cast<unsigned>(error));
            }
        }
        m_logger->info("started {} glove at {} Hz", hand_name(is_left), omniglove_device_nominal_source_rate_hz(device));
    }

    for (bool is_left : { true, false })
    {
        const auto& hand = hand_state(is_left);
        if (hand.tactile && !hand.stream)
        {
            m_logger->warn("configured {} tactile glove was not discovered", hand_name(is_left));
        }
    }
    if (std::none_of(m_hands.begin(), m_hands.end(), [](const auto& hand) { return hand.stream.has_value(); }))
    {
        throw std::runtime_error("no left or right Omniglove POST_DATA stream could be started");
    }
}

void OmniglovePlugin::stream_callback(const omniglove_stream_sample_t* sample, void* user_data) noexcept
{
    if (sample == nullptr || user_data == nullptr)
    {
        return;
    }
    auto* context = static_cast<StreamContext*>(user_data);
    try
    {
        context->plugin->on_sample(*sample, context->is_left);
    }
    catch (...)
    {
        // Exceptions must reach update(), never cross the SDK's C callback boundary.
        std::lock_guard<std::mutex> lock(context->plugin->m_frame_mutex);
        if (!context->plugin->m_callback_error)
        {
            context->plugin->m_callback_error = std::current_exception();
        }
    }
}

void OmniglovePlugin::on_sample(const omniglove_stream_sample_t& sample, bool is_left)
{
    // The SDK data union may only be read through the member selected by kind.
    const bool post_data_present = sample.kind == OMNIGLOVE_STREAM_POST_DATA && sample.data.postdata != nullptr;
    if (!post_data_present || sample.layout_version != OMNIGLOVE_STREAM_POST_LAYOUT_VERSION ||
        sample.sample_monotonic_ns > std::numeric_limits<int64_t>::max())
    {
        throw std::runtime_error(std::string(hand_name(is_left)) + " SDK sample contract mismatch: kind=" +
                                 std::to_string(sample.kind) + " layout=" + std::to_string(sample.layout_version) +
                                 " post_data_present=" + std::to_string(post_data_present) +
                                 " timestamp=" + std::to_string(sample.sample_monotonic_ns));
    }

    {
        std::lock_guard<std::mutex> lock(m_frame_mutex);
        m_inputs[hand_index(is_left)].last_received_ns = core::os_monotonic_now_ns();
    }
    auto result = convert_post_data(*sample.data.postdata, is_left);
    const auto* joints = std::get_if<HandJoints>(&result);
    if (joints == nullptr)
    {
        m_logger->debug("{} POST_DATA rejected: {}", hand_name(is_left),
                        conversion_status_name(std::get<ConversionStatus>(result)));
        return;
    }
    HandFrame converted;
    converted.joints = *joints;
    converted.sample_monotonic_ns = static_cast<int64_t>(sample.sample_monotonic_ns);
    converted.connection_generation = sample.connection_generation;
    converted.source_sequence = sample.source_sequence;

    std::lock_guard<std::mutex> lock(m_frame_mutex);
    m_inputs[hand_index(is_left)].frame = converted;
}

OmniglovePlugin::HandState& OmniglovePlugin::hand_state(bool is_left)
{
    return m_hands[hand_index(is_left)];
}

void OmniglovePlugin::pump_hand(HandState& hand, bool is_left, const CallbackState& input)
{
    const auto& frame = input.frame;
    auto& injector = hand.injector;
    const int64_t now_ns = core::os_monotonic_now_ns();
    const bool fresh =
        frame && frame->sample_monotonic_ns <= now_ns && now_ns - frame->sample_monotonic_ns < kStaleThresholdNs;
    if (!fresh)
    {
        if (injector)
        {
            m_logger->info("{} hand inactive: SDK frame stale or invalid", hand_name(is_left));
        }
        injector.reset();
        const bool receiving = input.last_received_ns > 0 && now_ns - input.last_received_ns < kStaleThresholdNs;
        hand.state = receiving ? core::PluginDeviceState_DEGRADED : core::PluginDeviceState_DISCONNECTED;
        hand.reason = receiving ? core::PluginDeviceReason_NO_CURRENT_DATA : core::PluginDeviceReason_NO_HARDWARE_SIGNAL;
        return;
    }
    if (frame->sample_monotonic_ns == hand.last_pushed_ns)
    {
        return;
    }

    const XrTime time = m_time_converter->convert_monotonic_ns_to_xrtime(frame->sample_monotonic_ns);
    const plugin_utils::WristSample wrist = m_wrist_source->query(is_left, time);
    if (!wrist.valid)
    {
        if (injector)
        {
            m_logger->info("{} hand inactive: wrist pose unavailable", hand_name(is_left));
        }
        injector.reset();
        hand.state = core::PluginDeviceState_DEGRADED;
        hand.reason = core::PluginDeviceReason_NO_CURRENT_DATA;
        return;
    }

    if (!injector)
    {
        const auto handles = m_session->get_handles();
        injector = std::make_unique<plugin_utils::HandInjector>(
            handles.instance, handles.session, is_left ? XR_HAND_LEFT_EXT : XR_HAND_RIGHT_EXT, handles.space);
        m_logger->info("{} hand active: connection generation {}, source sequence {}", hand_name(is_left),
                       frame->connection_generation, frame->source_sequence);
    }

    auto joints = frame->joints;
    for (auto& joint : joints)
    {
        if ((joint.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) == 0)
        {
            continue;
        }
        joint.pose = oxr_utils::multiply_poses(wrist.pose, joint.pose);
        if (wrist.tracked)
        {
            joint.locationFlags |= kTrackedFlags;
        }
    }
    injector->push(joints.data(), time);
    hand.last_pushed_ns = frame->sample_monotonic_ns;
    hand.state = core::PluginDeviceState_CONNECTED;
    hand.reason = core::PluginDeviceReason_NONE;
}

void OmniglovePlugin::update()
{
    std::array<CallbackState, 2> inputs;
    std::exception_ptr callback_error;
    {
        std::lock_guard<std::mutex> lock(m_frame_mutex);
        inputs = m_inputs;
        callback_error = m_callback_error;
    }
    if (callback_error)
    {
        std::rethrow_exception(callback_error);
    }
    m_deviceio_session->update();
    for (bool is_left : { true, false })
    {
        pump_hand(hand_state(is_left), is_left, inputs[hand_index(is_left)]);
    }
    const auto& left = hand_state(true);
    const auto& right = hand_state(false);
    std::vector<plugin_utils::PluginDeviceStatusEntry> entries = { { "/hand/left", left.state, left.reason, {} },
                                                                   { "/hand/right", right.state, right.reason, {} } };
    for (bool is_left : { true, false })
    {
        const auto& hand = hand_state(is_left);
        if (hand.tactile_requested)
        {
            auto state = core::PluginDeviceState_DEGRADED;
            auto reason = core::PluginDeviceReason_DEVICE_ERROR;
            if (hand.tactile && !hand.device)
            {
                state = core::PluginDeviceState_DISCONNECTED;
                reason = core::PluginDeviceReason_NO_HARDWARE_SIGNAL;
            }
            else if (hand.tactile_started)
            {
                const auto tactile_state = hand.tactile->state();
                if (tactile_state == TactileSource::State::Publishing)
                {
                    state = core::PluginDeviceState_CONNECTED;
                    reason = core::PluginDeviceReason_NONE;
                }
                else if (tactile_state == TactileSource::State::NoCurrentData)
                {
                    reason = core::PluginDeviceReason_NO_CURRENT_DATA;
                }
            }
            entries.push_back({ std::string("/glove/omniglove_") + hand_name(is_left), state, reason, {} });
        }
    }
    m_status_publisher->publish_if_changed(entries, core::os_monotonic_now_ns());
}

} // namespace plugins::omniglove
