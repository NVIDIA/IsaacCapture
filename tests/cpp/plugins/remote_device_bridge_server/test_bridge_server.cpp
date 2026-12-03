// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// End-to-end tests of the real BridgeServer (fork per client) over loopback TCP. The bridge runs in a forked
// process so the test's client threads never exist in a process that forks; its plugin session is a fake that
// logs every call, so no OpenXR runtime is involved. Bridge and fake output share one log file.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <oxr_utils/os_time.hpp>
#include <remote_device_bridge/bridge_server.hpp>
#include <remote_device_bridge/latency_stats.hpp>
#include <remote_plugin_session/bridge_limits.hpp>
#include <remote_plugin_session/protocol_frame.hpp>
#include <remote_plugin_session/protocol_payloads.hpp>
#include <remote_plugin_session/remote_plugin_session.hpp>
#include <remote_plugin_session/tcp_transport.hpp>
#include <sys/resource.h>
#include <sys/wait.h>
#include <tcp/tcp_socket.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <poll.h>
#include <pthread.h>
#include <regex>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace remote_plugin_session;
using core::Endpoint;
using core::TcpSocket;
using remote_device_bridge::BridgeOptions;
using remote_device_bridge::BridgeServer;
namespace protocol = remote_plugin_protocol;

namespace
{

using Ms = std::chrono::milliseconds;
constexpr Ms kWait{ 5000 };
constexpr int64_t kMs = 1'000'000;

//! Read by the fake session in the bridge process; set before BridgeProcess forks.
struct FakeBehavior
{
    int first_push_delay_ms = 0;
    int push_delay_ms = 0; //!< every hand push takes this long, like a slow OpenXR push
    int left_push_delay_ms = 0; //!< left-hand pushes only take this long
    XrResult hand_create_result = XR_SUCCESS; //!< xrCreatePushDeviceNV result the fake reports
    int pull_update_delay_ms = 0; //!< stands in for the OpenXR work of a real pull update
    //! The session factory takes this long, like an OpenXR session waiting for a headset.
    int session_create_delay_ms = 0;
    std::string session_throws_for; //!< the session factory throws a non-std exception for this app name
    std::string session_throws_std_for; //!< the session factory throws std::runtime_error for this app name
    int schema_push_delay_ms = 0; //!< every schema push takes this long
    bool hand_push_throws = false; //!< hand pushes throw std::runtime_error, like a failed OpenXR push
    //! A HEARTBEAT sent by a thread that has received bytes is written, then held this long, like a send() into a link
    //! that takes that long to drain (see __wrap_send). In a bridge child that is the reader and also the run thread
    //! (it read HELLO); the run thread sends HEARTBEATs only while idle, so a test that holds it in a push holds only
    //! the reader's.
    int reader_heartbeat_hold_ms = 0;
    //! In the bridge process, the first allocation after each fork() (in the parent) throws std::bad_alloc.
    bool fail_alloc_after_fork = false;
};
FakeBehavior g_fake;

//! Set by a pthread_atfork parent handler (see FakeBehavior::fail_alloc_after_fork); the next operator new throws.
std::atomic<bool> g_fail_next_alloc{ false };

std::atomic<bool> g_bridge_stop{ false };
thread_local bool t_received_bytes = false; //!< this thread has received bytes (see reader_heartbeat_hold_ms)

} // namespace

// Replaced so a test can make one allocation fail (g_fail_next_alloc); otherwise plain malloc/free.
void* operator new(std::size_t size)
{
    if (g_fail_next_alloc.exchange(false))
    {
        throw std::bad_alloc();
    }
    if (void* const memory = std::malloc(size == 0 ? 1 : size))
    {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}

// The test links with --wrap=send and --wrap=recv (see CMakeLists.txt): every send() and recv() of the bridge code
// linked in here passes through these, and goes to the real call unless g_fake asks otherwise.

extern "C" ssize_t __real_send(int fd, const void* data, size_t size, int flags);
extern "C" ssize_t __real_recv(int fd, void* data, size_t size, int flags);

extern "C" ssize_t __wrap_recv(int fd, void* data, size_t size, int flags)
{
    const ssize_t n = __real_recv(fd, data, size, flags);
    if (n > 0)
    {
        t_received_bytes = true;
    }
    return n;
}

extern "C" ssize_t __wrap_send(int fd, const void* data, size_t size, int flags)
{
    const ssize_t n = __real_send(fd, data, size, flags);
    if (g_fake.reader_heartbeat_hold_ms > 0 && t_received_bytes && n > 0 && size >= remote_plugin_protocol::kHeaderSize &&
        static_cast<const uint8_t*>(data)[remote_plugin_protocol::kTypeOffset] ==
            static_cast<uint8_t>(remote_plugin_protocol::FrameType::Heartbeat))
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(g_fake.reader_heartbeat_hold_ms));
    }
    return n;
}

namespace
{

void on_sigterm(int)
{
    g_bridge_stop.store(true);
}

//! Same category name and what() text as plugin_utils' CheckXrResult.
class XrResultCategory final : public std::error_category
{
public:
    const char* name() const noexcept override
    {
        return "XrResult";
    }
    std::string message(int value) const override
    {
        return std::to_string(value);
    }
};

void log_event(const std::string& line)
{
    std::cout << "[fake pid=" << getpid() << "] " << line << std::endl;
}

const char* side(XrHandEXT hand)
{
    return hand == XR_HAND_LEFT_EXT ? "left" : "right";
}

class FakeHandChannel final : public core::IHandTrackingPushChannel
{
public:
    explicit FakeHandChannel(XrHandEXT hand) : m_hand(hand)
    {
        log_event(std::string("open hand ") + side(hand));
    }
    ~FakeHandChannel() override
    {
        log_event(std::string("close hand ") + side(m_hand));
    }
    void push(const XrHandJointLocationEXT*, int64_t sample_time_local_common_clock_ns) override
    {
        log_event(std::string("push start hand ") + side(m_hand)); // the run thread is inside the push from here
        if (g_fake.hand_push_throws)
        {
            throw std::runtime_error(std::string("hand ") + side(m_hand) + " push failed");
        }
        if (m_pushes++ == 0 && g_fake.first_push_delay_ms > 0)
        {
            std::this_thread::sleep_for(Ms(g_fake.first_push_delay_ms));
        }
        if (g_fake.push_delay_ms > 0)
        {
            std::this_thread::sleep_for(Ms(g_fake.push_delay_ms));
        }
        if (m_hand == XR_HAND_LEFT_EXT && g_fake.left_push_delay_ms > 0)
        {
            std::this_thread::sleep_for(Ms(g_fake.left_push_delay_ms));
        }
        log_event(std::string("push hand ") + side(m_hand) + " t=" + std::to_string(sample_time_local_common_clock_ns));
    }

private:
    XrHandEXT m_hand;
    uint64_t m_pushes = 0;
};

class FakeSchemaChannel final : public core::ISchemaPushChannel
{
public:
    explicit FakeSchemaChannel(core::SchemaPusherConfig config) : m_config(std::move(config))
    {
        log_event("open schema " + m_config.collection_id);
    }
    ~FakeSchemaChannel() override
    {
        log_event("close schema " + m_config.collection_id);
    }
    void push_buffer(const uint8_t*, size_t size, int64_t, int64_t) override
    {
        log_event("push start schema " + m_config.collection_id);
        std::this_thread::sleep_for(Ms(g_fake.schema_push_delay_ms));
        log_event("push schema " + m_config.collection_id + " size=" + std::to_string(size));
    }

private:
    core::SchemaPusherConfig m_config;
};

//! What the fake wrist source reports for each hand: different orientation and position per side, so a WRIST_SAMPLE
//! labelled with the wrong hand is visible on the wire.
XrPosef fake_wrist_pose(XrHandEXT hand)
{
    return hand == XR_HAND_LEFT_EXT ? XrPosef{ { 0.0f, 0.0f, 0.0f, 1.0f }, { -0.25f, 1.0f, -0.5f } } :
                                      XrPosef{ { 0.0f, 1.0f, 0.0f, 0.0f }, { 0.25f, 1.25f, -0.375f } };
}

bool same_pose(const XrPosef& a, const XrPosef& b)
{
    return a.orientation.x == b.orientation.x && a.orientation.y == b.orientation.y &&
           a.orientation.z == b.orientation.z && a.orientation.w == b.orientation.w && a.position.x == b.position.x &&
           a.position.y == b.position.y && a.position.z == b.position.z;
}

//! Exact text of a pose (hex floats), for comparing what the bridge-side wrist source was built from.
std::string pose_text(const XrPosef& pose)
{
    char text[256];
    std::snprintf(text, sizeof(text), "q=(%a %a %a %a) p=(%a %a %a)", pose.orientation.x, pose.orientation.y,
                  pose.orientation.z, pose.orientation.w, pose.position.x, pose.position.y, pose.position.z);
    return text;
}

std::string wrist_config_text(const core::WristTrackingSourceConfig& config)
{
    return "mode=" + std::to_string(static_cast<int>(config.mode)) + " left " + pose_text(config.left_aim_to_wrist) +
           " right " + pose_text(config.right_aim_to_wrist);
}

class FakeWristSource final : public core::IWristTrackingSource
{
public:
    //! Logs the config it was built from, as the OpenXR wrist source would apply it.
    explicit FakeWristSource(const core::WristTrackingSourceConfig& config)
    {
        log_event("wrist source " + wrist_config_text(config));
    }
    core::WristTrackingSample query(XrHandEXT hand, int64_t) override
    {
        return { .pose = fake_wrist_pose(hand), .valid = true, .tracked = true };
    }
};

//! Created with the session, like the OpenXR one; the wrist source exists only when HELLO declared it.
class FakePullChannel final : public core::IPluginPullChannel
{
public:
    explicit FakePullChannel(const std::optional<core::WristTrackingSourceConfig>& wrist)
    {
        if (wrist)
        {
            m_wrist.emplace(*wrist);
        }
    }
    void update() override
    {
        std::this_thread::sleep_for(Ms(g_fake.pull_update_delay_ms));
    }
    const core::ITrackerImpl& get_tracker_impl(const core::ITracker&) const override
    {
        throw std::runtime_error("no trackers");
    }
    core::IWristTrackingSource& wrist_tracking_source() override
    {
        if (!m_wrist)
        {
            throw std::logic_error("wrist tracking pull was not declared");
        }
        return *m_wrist;
    }

private:
    std::optional<FakeWristSource> m_wrist;
};

class FakeSession final : public core::IPluginSession
{
public:
    FakeSession(const std::string& app_name, const core::PluginSessionRequirements& requirements)
        : m_pull(requirements.wrist_tracking_pull)
    {
        std::this_thread::sleep_for(Ms(g_fake.session_create_delay_ms));
        if (app_name == g_fake.session_throws_for)
        {
            throw 42; // not a std::exception
        }
        if (app_name == g_fake.session_throws_std_for)
        {
            throw std::runtime_error("no OpenXR runtime");
        }
        log_event("session open app=" + app_name);
    }
    ~FakeSession() override
    {
        log_event("session closed");
    }
    core::IPluginPullChannel& pull_channel() override
    {
        return m_pull;
    }
    std::unique_ptr<core::ISchemaPushChannel> create_schema_push_channel(const core::SchemaPusherConfig& config) override
    {
        return std::make_unique<FakeSchemaChannel>(config);
    }
    std::unique_ptr<core::IHandTrackingPushChannel> create_hand_tracking_push_channel(XrHandEXT hand) override
    {
        if (XR_FAILED(g_fake.hand_create_result))
        {
            static const XrResultCategory category;
            throw std::system_error(g_fake.hand_create_result, category,
                                    std::string("xrCreatePushDeviceNV(") + side(hand) + ") failed with XrResult");
        }
        return std::make_unique<FakeHandChannel>(hand);
    }

private:
    FakePullChannel m_pull;
};

bool wait_until(const std::function<bool()>& predicate, Ms timeout = kWait)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(Ms(10));
    }
    return true;
}

size_t count(const std::string& text, const std::string& needle)
{
    size_t n = 0;
    for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size()))
    {
        ++n;
    }
    return n;
}

//! Sum of every "<key>=<n>" on the bridge's status lines.
uint64_t status_sum(const std::string& log, const std::string& key)
{
    const std::regex pattern(" [0-9.]+s: (?:.*[ |])?" + key + "=([0-9]+)");
    uint64_t sum = 0;
    std::istringstream lines(log);
    for (std::string line; std::getline(lines, line);)
    {
        std::smatch match;
        if (std::regex_search(line, match, pattern))
        {
            sum += std::stoull(match[1]);
        }
    }
    return sum;
}

//! Sample times the fake pushed for one hand, in push order.
std::vector<int64_t> pushed_times(const std::string& log, const char* hand_side)
{
    const std::regex pattern(std::string("push hand ") + hand_side + " t=(-?[0-9]+)");
    std::vector<int64_t> times;
    for (std::sregex_iterator it(log.begin(), log.end(), pattern), end; it != end; ++it)
    {
        times.push_back(std::stoll((*it)[1]));
    }
    return times;
}

//! The bridge in its own process, logging to a temp file. The destructor stops it like Ctrl-C would.
class BridgeProcess
{
public:
    //! Throws std::runtime_error, with the bridge's log, when the bridge does not report its port; nothing is left
    //! behind then (the destructor does not run for a constructor that throws).
    explicit BridgeProcess(BridgeOptions options = {})
    {
        options.listen = Endpoint{ "127.0.0.1", 0 };
        std::string path = (std::filesystem::temp_directory_path() / "remote_device_bridge_test_XXXXXX").string();
        const int log_fd = mkstemp(path.data());
        REQUIRE(log_fd >= 0);
        close(log_fd);
        m_log_path = path;
        // Until the constructor finishes, this stops and reaps the bridge and removes its log if anything leaves early.
        struct Cleanup
        {
            BridgeProcess& bridge;
            bool armed = true;
            ~Cleanup()
            {
                if (armed)
                {
                    // The constructor's exception already carries the log.
                    bridge.stop_and_remove_log(false);
                }
            }
        } cleanup{ *this };

        int ready[2];
        REQUIRE(pipe(ready) == 0);
        std::cout.flush();
        std::cerr.flush();
        std::fflush(nullptr);
        m_pid = fork();
        REQUIRE(m_pid >= 0);
        if (m_pid == 0)
        {
            close(ready[0]);
            run_bridge(options, ready[1]);
        }
        close(ready[1]);
        pollfd fd{ ready[0], POLLIN, 0 };
        uint16_t port = 0;
        if (poll(&fd, 1, static_cast<int>(kWait.count())) == 1 && read(ready[0], &port, sizeof(port)) == sizeof(port))
        {
            m_port = port;
        }
        close(ready[0]);
        if (m_port == 0)
        {
            throw std::runtime_error("the bridge did not start; its log:\n" + log());
        }
        cleanup.armed = false;
    }

    ~BridgeProcess()
    {
        stop_and_remove_log();
    }

    BridgeProcess(const BridgeProcess&) = delete;
    BridgeProcess& operator=(const BridgeProcess&) = delete;

    uint16_t port() const
    {
        return m_port;
    }

    pid_t pid() const
    {
        return m_pid;
    }

private:
    //! Stops the bridge like Ctrl-C would (SIGKILL after 10 s), reaps it, and removes its log; with `print_log`, prints
    //! the log first when a test is failing or the bridge did not stop.
    void stop_and_remove_log(bool print_log = true)
    {
        if (m_pid <= 0)
        {
            std::filesystem::remove(m_log_path);
            return;
        }
        kill(m_pid, SIGTERM);
        int status = 0;
        const bool exited = wait_until([&] { return waitpid(m_pid, &status, WNOHANG) == m_pid; }, Ms(10000));
        if (!exited)
        {
            kill(m_pid, SIGKILL);
            waitpid(m_pid, &status, 0);
        }
        if (print_log && (std::uncaught_exceptions() > 0 || !exited))
        {
            std::cerr << "---- bridge log ----\n" << log() << "--------------------" << std::endl;
        }
        std::filesystem::remove(m_log_path);
        m_pid = -1;
    }

public:
    std::string log() const
    {
        std::ifstream file(m_log_path);
        std::stringstream text;
        text << file.rdbuf();
        return text.str();
    }

    size_t count(const std::string& needle) const
    {
        return ::count(log(), needle);
    }

    bool wait_log(const std::string& needle, size_t times = 1, Ms timeout = kWait) const
    {
        return wait_until([&] { return count(needle) >= times; }, timeout);
    }

    //! pid of the bridge child serving the client that sent HELLO with `app_name`.
    pid_t client_pid(const std::string& app_name) const
    {
        const std::regex pattern("\\[fake pid=([0-9]+)\\] session open app=" + app_name + "\n");
        const std::string text = log();
        std::smatch match;
        return std::regex_search(text, match, pattern) ? static_cast<pid_t>(std::stoi(match[1])) : 0;
    }

private:
    [[noreturn]] void run_bridge(const BridgeOptions& options, int ready_fd)
    {
        const int log_fd = open(m_log_path.c_str(), O_WRONLY | O_APPEND);
        dup2(log_fd, STDOUT_FILENO);
        dup2(log_fd, STDERR_FILENO);
        close(log_fd);
        std::signal(SIGTERM, on_sigterm);
        if (g_fake.fail_alloc_after_fork)
        {
            pthread_atfork(
                nullptr, [] { g_fail_next_alloc.store(true); }, nullptr);
        }
        uint16_t port = 0;
        try
        {
            BridgeServer server(options,
                                [](const std::string& app_name) -> core::PluginSessionFactory
                                {
                                    return [app_name](const core::PluginSessionRequirements& requirements,
                                                      std::vector<std::shared_ptr<core::ITracker>>)
                                    { return std::make_unique<FakeSession>(app_name, requirements); };
                                });
            port = server.port();
            (void)!write(ready_fd, &port, sizeof(port));
            close(ready_fd);
            server.run(g_bridge_stop);
        }
        catch (const std::exception& e)
        {
            std::cerr << "bridge failed: " << e.what() << std::endl;
            (void)!write(ready_fd, &port, sizeof(port));
        }
        std::cout.flush();
        std::cerr.flush();
        _exit(0);
    }

    std::string m_log_path;
    pid_t m_pid = -1;
    uint16_t m_port = 0;
};

//! Speaks the wire protocol by hand: optionally no HELLO, any capture time, no PONGs. Heartbeats keep the bridge's
//! 3 s peer timeout away.
class RawClient
{
public:
    explicit RawClient(uint16_t port, bool send_hello = true, core::WristTrackingSourceConfig wrist = {})
        : m_transport(std::make_unique<TcpTransport>(TcpSocket::connect(Endpoint{ "127.0.0.1", port }, kWait)))
    {
        if (!send_hello)
        {
            return;
        }
        protocol::Hello hello;
        hello.app_name = "raw";
        hello.requirements = { .schema_push = true, .hand_tracking_push = true, .wrist_tracking_pull = wrist };
        send(protocol::FrameType::Hello, protocol::kSessionChannelId, protocol::encode_hello(hello));
        m_heartbeat = std::thread(
            [this]
            {
                while (!m_stop.load())
                {
                    send(protocol::FrameType::Heartbeat, protocol::kSessionChannelId, {});
                    std::this_thread::sleep_for(Ms(300));
                }
            });
    }

    ~RawClient()
    {
        disconnect();
    }

    bool send(protocol::FrameType type, uint16_t channel_id, const std::vector<uint8_t>& payload)
    {
        return send_frame(protocol::encode_frame(type, channel_id, payload));
    }

    bool send_hand_sample(uint16_t channel_id, int64_t capture_ns)
    {
        const std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> joints{};
        return send_frame(protocol::encode_hand_sample_frame(channel_id, joints, capture_ns));
    }

    //! A hand sample whose header claims it was sent at `t_send_ns` (client clock).
    bool send_hand_sample_sent_at(uint16_t channel_id, int64_t capture_ns, int64_t t_send_ns)
    {
        const std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> joints{};
        return send_frame(protocol::encode_hand_sample_frame(channel_id, joints, capture_ns), t_send_ns);
    }

    bool send_schema_sample(uint16_t channel_id, size_t size, int64_t capture_ns, int64_t raw_device_ns)
    {
        const std::vector<uint8_t> bytes(size, 0x5A);
        return send_frame(protocol::encode_schema_sample_frame(channel_id, bytes, capture_ns, raw_device_ns));
    }

    //! Next frame of `type`; frames of other types are counted and skipped.
    std::optional<protocol::Frame> wait_for(protocol::FrameType type, Ms timeout = kWait)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline)
        {
            std::vector<uint8_t> bytes;
            const auto left = std::chrono::duration_cast<Ms>(deadline - std::chrono::steady_clock::now());
            const ReceiveResult result = m_transport->receive(bytes, std::max(left, Ms(1)));
            if (result == ReceiveResult::Timeout)
            {
                continue;
            }
            if (result != ReceiveResult::Ok)
            {
                return std::nullopt;
            }
            protocol::Frame frame = protocol::split_frame(std::move(bytes));
            m_receive_ns[frame.header.type].push_back(core::os_monotonic_now_ns());
            if (frame.header.type == type)
            {
                return frame;
            }
        }
        return std::nullopt;
    }

    //! Receive times of every frame of `type` seen so far.
    const std::vector<int64_t>& received(protocol::FrameType type)
    {
        return m_receive_ns[type];
    }

    void disconnect()
    {
        m_stop.store(true);
        if (m_heartbeat.joinable())
        {
            m_heartbeat.join();
        }
        m_transport->shutdown();
    }

private:
    bool send_frame(std::vector<uint8_t> frame, std::optional<int64_t> t_send_ns = std::nullopt)
    {
        std::lock_guard<std::mutex> lock(m_send_mutex);
        protocol::stamp_header(frame, m_seq++, t_send_ns.value_or(core::os_monotonic_now_ns()));
        return m_transport->send(frame.data(), frame.size());
    }

    std::unique_ptr<ITransport> m_transport;
    std::mutex m_send_mutex;
    uint32_t m_seq = 0;
    std::map<protocol::FrameType, std::vector<int64_t>> m_receive_ns;
    std::atomic<bool> m_stop{ false };
    std::thread m_heartbeat;
};

bool accepted(RawClient& client)
{
    const auto ack = client.wait_for(protocol::FrameType::HelloAck);
    return ack.has_value() && protocol::decode_hello_ack(ack->payload).accepted;
}

core::SchemaPusherConfig schema_config(const std::string& collection_id, size_t max_flatbuffer_size)
{
    return { .collection_id = collection_id,
             .max_flatbuffer_size = max_flatbuffer_size,
             .tensor_identifier = "tensor",
             .localized_name = collection_id,
             .app_name = "test" };
}

std::unique_ptr<RemotePluginSession> connect(uint16_t port, const std::string& app_name)
{
    return std::make_unique<RemotePluginSession>(
        std::make_unique<TcpTransport>(TcpSocket::connect(Endpoint{ "127.0.0.1", port }, kWait)), app_name,
        core::PluginSessionRequirements{
            .schema_push = true, .hand_tracking_push = true, .wrist_tracking_pull = core::WristTrackingSourceConfig{} });
}

const std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> kJoints{};

//! Pushes to `channel` every 10 ms on a thread until destroyed.
class Streamer
{
public:
    explicit Streamer(core::IHandTrackingPushChannel& channel)
        : m_thread(
              [this, &channel]
              {
                  // A push on a lost session throws; the streamer stops there instead of ending the test process.
                  try
                  {
                      while (!m_stop.load())
                      {
                          channel.push(kJoints.data(), core::os_monotonic_now_ns());
                          std::this_thread::sleep_for(Ms(10));
                      }
                  }
                  catch (const std::exception&)
                  {
                  }
              })
    {
    }
    ~Streamer()
    {
        m_stop.store(true);
        m_thread.join();
    }

private:
    std::atomic<bool> m_stop{ false };
    std::thread m_thread;
};

//! True while `pid` exists and has not exited (a zombie has).
bool running(pid_t pid)
{
    std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
    std::string text;
    std::getline(stat, text);
    const size_t close = text.rfind(')');
    return close != std::string::npos && close + 2 < text.size() && text[close + 2] != 'Z';
}

//! Child processes of `pid`.
std::vector<pid_t> children_of(pid_t pid)
{
    std::ifstream file("/proc/" + std::to_string(pid) + "/task/" + std::to_string(pid) + "/children");
    std::vector<pid_t> children;
    for (pid_t child = 0; file >> child;)
    {
        children.push_back(child);
    }
    return children;
}

//! Largest "queue_max=<n>" on the bridge's status lines.
uint64_t queue_max(const std::string& log)
{
    const std::regex pattern("queue_max=([0-9]+)");
    uint64_t max = 0;
    for (std::sregex_iterator it(log.begin(), log.end(), pattern), end; it != end; ++it)
    {
        max = std::max<uint64_t>(max, std::stoull((*it)[1]));
    }
    return max;
}

} // namespace

TEST_CASE("Bridge opens plugin-session channels only on OPEN and releases them on CLOSE and disconnect",
          "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(bridge.wait_log("session open app=raw"));

    std::this_thread::sleep_for(Ms(300));
    REQUIRE(bridge.count("] open ") == 0);

    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));
    REQUIRE(client.send(protocol::FrameType::Close, 1, {}));
    REQUIRE(bridge.wait_log("close hand left"));

    REQUIRE(client.send(protocol::FrameType::OpenHand, 2, protocol::encode_open_hand(XR_HAND_RIGHT_EXT)));
    REQUIRE(client.send(protocol::FrameType::OpenSchema, 3, protocol::encode_open_schema(schema_config("sensors", 256))));
    REQUIRE(client.send(protocol::FrameType::OpenPull, 4, {}));
    REQUIRE(bridge.wait_log("channel 4: pull channel opened with wrist source"));

    // Disconnect without CLOSE: the bridge releases everything, push channels before the session (which owns the
    // pull channel).
    client.disconnect();
    REQUIRE(bridge.wait_log("session closed"));
    const std::string log = bridge.log();
    REQUIRE(count(log, "close hand right") == 1);
    REQUIRE(count(log, "close schema sensors") == 1);
    REQUIRE(log.find("close hand right") < log.find("session closed"));
    REQUIRE(log.find("close schema sensors") < log.find("session closed"));
}

TEST_CASE("Bridge maps the sender's capture time by the clock offset only", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));

    // Same host, same CLOCK_MONOTONIC: the offset is ~0, so the pushed time is the capture time give or take
    // the loopback delay.
    const int64_t capture_ns = core::os_monotonic_now_ns() - 100 * kMs;
    REQUIRE(client.send_hand_sample(1, capture_ns));
    REQUIRE(bridge.wait_log("push hand left"));
    const std::vector<int64_t> pushed = pushed_times(bridge.log(), "left");
    REQUIRE(pushed.size() == 1);
    INFO("pushed - capture = " << pushed[0] - capture_ns << " ns");
    REQUIRE(std::abs(pushed[0] - capture_ns) < 5 * kMs);
}

TEST_CASE("A session factory slower than the peer timeout does not end the session", "[remote_device_bridge][unit]")
{
    // Like RemotePluginSession, the client sends nothing while it waits for HELLO_ACK, so the bridge's peer timeout
    // must start at the ACK. Its first frame after the ACK arrives 200 ms later, as over a link with that much delay.
    g_fake.session_create_delay_ms = static_cast<int>((kPeerTimeout + Ms(500)).count());
    BridgeProcess bridge;
    g_fake = {};
    RawClient client(bridge.port(), false);
    protocol::Hello hello;
    hello.app_name = "slow_start";
    hello.requirements = { .hand_tracking_push = true };
    REQUIRE(client.send(protocol::FrameType::Hello, protocol::kSessionChannelId, protocol::encode_hello(hello)));
    REQUIRE(accepted(client));
    std::this_thread::sleep_for(Ms(200));

    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    for (int i = 0; i < 100; ++i) // 1 s of samples at 100 Hz
    {
        client.send_hand_sample(1, core::os_monotonic_now_ns());
        std::this_thread::sleep_for(Ms(10));
    }
    const bool pushed = bridge.wait_log("push hand left", 90);
    const bool alive = client.wait_for(protocol::FrameType::Heartbeat, Ms(1000)).has_value(); // the bridge is still
                                                                                              // there
    INFO("bridge log:\n" << bridge.log());
    CHECK(pushed);
    CHECK(alive);
    CHECK(bridge.count("peer timeout") == 0);
}

TEST_CASE("A push that blocks longer than the peer timeout does not drop the client", "[remote_device_bridge][unit]")
{
    // The run thread is inside one push 1 s longer than the peer timeout; the client must still see heartbeats.
    g_fake.first_push_delay_ms = static_cast<int>((kPeerTimeout + Ms(1000)).count());
    BridgeProcess bridge;
    g_fake = {};
    std::unique_ptr<RemotePluginSession> client = connect(bridge.port(), "slow_push");
    auto hand = client->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    bool stayed = true;
    {
        const Streamer streamer(*hand);
        const auto end = std::chrono::steady_clock::now() + kPeerTimeout + Ms(2500);
        while (std::chrono::steady_clock::now() < end)
        {
            stayed = stayed && client->connected();
            std::this_thread::sleep_for(Ms(10));
        }
    }
    INFO("bridge log:\n" << bridge.log());
    CHECK(stayed);
    CHECK(bridge.count("push hand left") >= 50); // pushes resumed after the slow one
    CHECK(bridge.count("peer timeout") == 0);
}

TEST_CASE("A non-std exception in one client's process ends only that client", "[remote_device_bridge][unit]")
{
    g_fake.session_throws_for = "thrower";
    BridgeProcess bridge;
    g_fake = {};
    std::unique_ptr<RemotePluginSession> healthy = connect(bridge.port(), "healthy");
    auto hand = healthy->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    const Streamer streamer(*hand);
    REQUIRE(bridge.wait_log("push hand left"));

    REQUIRE_THROWS(connect(bridge.port(), "thrower")); // its process ends without an ACK
    REQUIRE(bridge.wait_log("exited (status 1)"));
    const size_t before = bridge.count("push hand left");
    const bool kept_pushing = wait_until([&] { return bridge.count("push hand left") >= before + 20; }, kWait);
    INFO("bridge log:\n" << bridge.log());
    CHECK(healthy->connected());
    CHECK(kept_pushing);
    CHECK(bridge.count("exited (signal") == 0);
    CHECK(bridge.count("[bridge c1] session closed") == 0);
}

TEST_CASE("Killing one client process leaves the bridge and the other clients running", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    auto a = connect(bridge.port(), "client_a");
    auto b = connect(bridge.port(), "client_b");
    auto a_left = a->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    auto b_right = b->create_hand_tracking_push_channel(XR_HAND_RIGHT_EXT);
    REQUIRE(bridge.wait_log("open hand left"));
    REQUIRE(bridge.wait_log("open hand right"));
    const pid_t a_pid = bridge.client_pid("client_a");
    REQUIRE(a_pid > 0);
    REQUIRE(bridge.client_pid("client_b") != a_pid);

    REQUIRE(kill(a_pid, SIGKILL) == 0);
    REQUIRE(bridge.wait_log("client pid " + std::to_string(a_pid) + " exited (signal 9)"));
    REQUIRE(wait_until([&] { return !a->connected(); }));

    const size_t before = bridge.count("push hand right");
    {
        Streamer streaming(*b_right);
        REQUIRE(bridge.wait_log("push hand right", before + 10));
    }
    REQUIRE(b->connected());

    // The parent is still accepting, and the dead child's hand is free again.
    auto c = connect(bridge.port(), "client_c");
    auto c_left = c->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    REQUIRE(bridge.wait_log("open hand left", 2));
    REQUIRE(c->stats().refused_channels.empty());
}

TEST_CASE("A second client opening an owned hand is refused and the owner keeps streaming", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    auto a = connect(bridge.port(), "client_a");
    auto b = connect(bridge.port(), "client_b");
    auto a_left = a->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    REQUIRE(bridge.wait_log("open hand left"));
    Streamer streaming(*a_left);
    REQUIRE(bridge.wait_log("push hand left", 5));

    auto b_left = b->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    REQUIRE(wait_until([&] { return b->stats().refused_channels.size() == 1; }));
    const std::string reason = b->stats().refused_channels.begin()->second;
    REQUIRE(reason == "hand left is already owned by bridge client c1; channel refused");
    REQUIRE(bridge.wait_log("refused: hand left is already owned by bridge client c1; channel refused"));
    REQUIRE(b->connected());

    // The refused client's session and other channels work; the owner never noticed.
    auto b_right = b->create_hand_tracking_push_channel(XR_HAND_RIGHT_EXT);
    b_left->push(kJoints.data(), core::os_monotonic_now_ns());
    b_right->push(kJoints.data(), core::os_monotonic_now_ns());
    REQUIRE(bridge.wait_log("push hand right"));
    const size_t before = bridge.count("push hand left");
    REQUIRE(bridge.wait_log("push hand left", before + 10));
    REQUIRE(a->connected());
    REQUIRE(a->stats().refused_channels.empty());
    REQUIRE(bridge.count("open hand left") == 1);
    REQUIRE(bridge.count("closing connection") == 0);
}

TEST_CASE("A hand the runtime refuses is a channel refusal, not a session error", "[remote_device_bridge][unit]")
{
    g_fake.hand_create_result = XR_ERROR_RUNTIME_FAILURE;
    BridgeProcess bridge;
    g_fake.hand_create_result = XR_SUCCESS;
    auto client = connect(bridge.port(), "client");
    auto left = client->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    REQUIRE(wait_until([&] { return client->stats().refused_channels.size() == 1; }));
    REQUIRE(client->stats().refused_channels.begin()->second ==
            "hand left is already owned by another OpenXR session (runtime refused the push device); channel refused");
    auto schema = client->create_schema_push_channel(schema_config("after", 64));
    REQUIRE(bridge.wait_log("open schema after"));
    REQUIRE(client->connected());
}

TEST_CASE("Any other runtime failure opening a hand ends the session", "[remote_device_bridge][unit]")
{
    XrResult result = XR_SUCCESS;
    SECTION("XR_ERROR_VALIDATION_FAILURE")
    {
        result = XR_ERROR_VALIDATION_FAILURE;
    }
    SECTION("XR_ERROR_SESSION_LOST")
    {
        result = XR_ERROR_SESSION_LOST;
    }
    g_fake.hand_create_result = result;
    BridgeProcess bridge;
    g_fake.hand_create_result = XR_SUCCESS;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));

    const std::string message = "xrCreatePushDeviceNV(left) failed with XrResult: " + std::to_string(result);
    const auto error = client.wait_for(protocol::FrameType::Error);
    REQUIRE(error.has_value());
    REQUIRE(error->header.channel_id == protocol::kSessionChannelId);
    REQUIRE(protocol::decode_error(error->payload) == message);
    REQUIRE(bridge.wait_log("[bridge c1] error: " + message + "; closing connection"));
    REQUIRE(bridge.wait_log("session closed"));
    REQUIRE(bridge.count("refused") == 0);
}

TEST_CASE("A schema channel above 32768 bytes is refused at open and the session keeps working",
          "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_schema_bytes = 32768;
    BridgeProcess bridge(options);
    auto client = connect(bridge.port(), "client");
    auto too_big = client->create_schema_push_channel(schema_config("tactile", 32769));
    auto at_cap = client->create_schema_push_channel(schema_config("at_cap", 32768));
    auto left = client->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);

    REQUIRE(wait_until([&] { return client->stats().refused_channels.size() == 1; }));
    const std::string reason = client->stats().refused_channels.begin()->second;
    REQUIRE(reason == "schema 'tactile' sample size 32769 bytes exceeds bridge cap 32768 bytes; channel refused");
    REQUIRE(bridge.wait_log("refused: " + reason));
    REQUIRE(bridge.wait_log("open schema at_cap"));
    REQUIRE(bridge.wait_log("open hand left"));
    REQUIRE(bridge.count("open schema tactile") == 0);

    const std::vector<uint8_t> bytes(100, 0x11);
    too_big->push_buffer(bytes.data(), bytes.size(), core::os_monotonic_now_ns(), 0);
    at_cap->push_buffer(bytes.data(), bytes.size(), core::os_monotonic_now_ns(), 0);
    left->push(kJoints.data(), core::os_monotonic_now_ns());
    REQUIRE(bridge.wait_log("push schema at_cap size=100"));
    REQUIRE(bridge.wait_log("push hand left"));

    too_big.reset(); // CLOSE for the refused id is accepted quietly
    at_cap->push_buffer(bytes.data(), bytes.size(), core::os_monotonic_now_ns(), 0);
    REQUIRE(bridge.wait_log("push schema at_cap size=100", 2));
    REQUIRE(client->connected());
    REQUIRE(bridge.count("closing connection") == 0);
    REQUIRE(bridge.count("CLOSE for unknown channel") == 0);
}

TEST_CASE("The 9th client gets HELLO_ACK 'bridge full' within 500 ms", "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_clients = 8;
    BridgeProcess bridge(options);
    std::vector<std::unique_ptr<RemotePluginSession>> clients;
    for (int i = 0; i < 8; ++i)
    {
        clients.push_back(connect(bridge.port(), "client" + std::to_string(i)));
    }
    REQUIRE(bridge.wait_log("session open app=", 8));

    SECTION("a client that sends HELLO")
    {
        const auto start = std::chrono::steady_clock::now();
        try
        {
            connect(bridge.port(), "ninth");
            FAIL("expected the bridge to refuse the 9th client");
        }
        catch (const std::runtime_error& e)
        {
            const auto took = std::chrono::steady_clock::now() - start;
            REQUIRE(took < Ms(500));
            REQUIRE(std::string(e.what()) == "RemotePluginSession: bridge rejected the session: bridge full");
        }
    }
    SECTION("a client that never sends HELLO")
    {
        const auto start = std::chrono::steady_clock::now();
        RawClient silent(bridge.port(), false);
        const auto ack = silent.wait_for(protocol::FrameType::HelloAck, Ms(1000));
        REQUIRE(ack.has_value());
        const auto took = std::chrono::steady_clock::now() - start;
        REQUIRE(took < Ms(500));
        const protocol::HelloAck decoded = protocol::decode_hello_ack(ack->payload);
        REQUIRE_FALSE(decoded.accepted);
        REQUIRE(decoded.reason == "bridge full");
    }
    REQUIRE(bridge.wait_log("refused: bridge full (8)"));
    for (const auto& client : clients)
    {
        REQUIRE(client->connected());
    }
}

TEST_CASE("A refused client whose HELLO is 400 ms late still gets 'bridge full'", "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_clients = 1;
    BridgeProcess bridge(options);
    auto first = connect(bridge.port(), "first");
    REQUIRE(bridge.wait_log("session open app=first"));

    protocol::Hello hello;
    hello.app_name = "late";
    std::vector<uint8_t> hello_frame =
        protocol::encode_frame(protocol::FrameType::Hello, protocol::kSessionChannelId, protocol::encode_hello(hello));
    protocol::stamp_header(hello_frame, 0, core::os_monotonic_now_ns());

    // The ACK is there before the HELLO is sent.
    TcpSocket socket = TcpSocket::connect(Endpoint{ "127.0.0.1", bridge.port() }, kWait);
    std::this_thread::sleep_for(Ms(400));
    auto late = std::make_unique<TcpTransport>(std::move(socket));
    std::vector<uint8_t> bytes;
    REQUIRE(late->receive(bytes, kWait) == ReceiveResult::Ok);
    REQUIRE(late->send(hello_frame.data(), hello_frame.size()));
    const protocol::Frame frame = protocol::split_frame(std::move(bytes));
    REQUIRE(frame.header.type == protocol::FrameType::HelloAck);
    const protocol::HelloAck ack = protocol::decode_hello_ack(frame.payload);
    REQUIRE_FALSE(ack.accepted);
    REQUIRE(ack.reason == "bridge full");
    // The refusal child read the late HELLO and closed; nothing else follows the ACK.
    REQUIRE(late->receive(bytes, Ms(2000)) == ReceiveResult::Closed);
    REQUIRE(bridge.wait_log("refused: bridge full (1)"));
    REQUIRE(first->connected());
}

TEST_CASE("A HELLO from a protocol version 0 sender gets HELLO_ACK(false) with the logged reason, then the close",
          "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;

    // A version-0 frame as the previous wire format sent it: HELLO payload led by its own u16 version (2).
    protocol::Hello hello;
    hello.app_name = "v0";
    std::vector<uint8_t> payload = protocol::encode_hello(hello);
    payload.insert(payload.begin(), { 2, 0 });
    std::vector<uint8_t> hello_frame =
        protocol::encode_frame(protocol::FrameType::Hello, protocol::kSessionChannelId, payload);
    hello_frame[protocol::kVersionOffset] = 0;
    protocol::stamp_header(hello_frame, 0, core::os_monotonic_now_ns());

    auto old_client = std::make_unique<TcpTransport>(TcpSocket::connect(Endpoint{ "127.0.0.1", bridge.port() }, kWait));
    REQUIRE(old_client->send(hello_frame.data(), hello_frame.size()));
    std::vector<uint8_t> bytes;
    REQUIRE(old_client->receive(bytes, kWait) == ReceiveResult::Ok);
    const protocol::Frame frame = protocol::split_frame(std::move(bytes));
    REQUIRE(frame.header.type == protocol::FrameType::HelloAck);
    const protocol::HelloAck ack = protocol::decode_hello_ack(frame.payload);
    REQUIRE_FALSE(ack.accepted);
    REQUIRE(ack.reason ==
            "bad HELLO (protocol: peer speaks protocol version 0, this build speaks version 1; rebuild the "
            "sender and the bridge from the same source)");
    REQUIRE(old_client->receive(bytes, Ms(2000)) == ReceiveResult::Closed);
    REQUIRE(bridge.wait_log("] " + ack.reason + "; dropping connection"));

    // The bridge keeps serving.
    auto current = connect(bridge.port(), "current");
    REQUIRE(current->connected());
}

TEST_CASE("With wrist pull, a hang-up still applies the client's CLOSEs and logs the disconnect",
          "[remote_device_bridge][unit]")
{
    // A slow pull update keeps the run thread inside tick(), so its next wrist send is the first to see the hang-up.
    g_fake.pull_update_delay_ms = 20;
    BridgeProcess bridge;
    g_fake.pull_update_delay_ms = 0;
    {
        auto client = connect(bridge.port(), "wrist");
        auto left = client->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
        left->push(kJoints.data(), core::os_monotonic_now_ns());
        REQUIRE(bridge.wait_log("push hand left"));
        REQUIRE(wait_until([&] { return client->stats().wrist_rx > 100; }));
    }
    REQUIRE(bridge.wait_log("session closed"));
    const std::string log = bridge.log();
    REQUIRE(count(log, "hand channel 2 closed") == 1);
    REQUIRE(count(log, "(pull) closed") == 1);
    REQUIRE(count(log, "client disconnected") == 1);
}

TEST_CASE("Bridge pushes the newest sample per pass, drops stale ones and applies every control frame",
          "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_sample_age = Ms(250);
    options.stats_period = Ms(500);
    g_fake.first_push_delay_ms = 200; // holds the bridge's run thread so the burst below queues up
    BridgeProcess bridge(options);
    g_fake.first_push_delay_ms = 0;

    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));

    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push start hand left")); // the 200 ms push has begun
    // 10 samples 10 ms apart with two control frames in the middle. The newest is applied ~150 ms after its
    // capture, inside the 250 ms staleness limit.
    const int64_t newest_ns = core::os_monotonic_now_ns();
    for (int i = 0; i < 10; ++i)
    {
        REQUIRE(client.send_hand_sample(1, newest_ns - (9 - i) * 10 * kMs));
        if (i == 4)
        {
            REQUIRE(client.send(
                protocol::FrameType::OpenSchema, 2, protocol::encode_open_schema(schema_config("control", 64))));
            REQUIRE(client.send(protocol::FrameType::OpenPull, 3, {}));
        }
    }

    REQUIRE(bridge.wait_log("push hand left", 2));
    REQUIRE(bridge.wait_log("open schema control"));
    REQUIRE(bridge.wait_log("pull channel opened"));
    REQUIRE(wait_until([&] { return status_sum(bridge.log(), "coalesced") == 9; }));
    const std::vector<int64_t> pushed = pushed_times(bridge.log(), "left");
    REQUIRE(pushed.size() == 2);
    INFO("pushed - newest = " << pushed[1] - newest_ns << " ns");
    REQUIRE(std::abs(pushed[1] - newest_ns) < 5 * kMs); // the newest, not one 10 ms older

    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns() - 1000 * kMs));
    REQUIRE(wait_until([&] { return status_sum(bridge.log(), "stale") == 1; }));
    REQUIRE(pushed_times(bridge.log(), "left").size() == 2);
    REQUIRE(status_sum(bridge.log(), "rx hand") == 12);
    REQUIRE(status_sum(bridge.log(), "applied") == 2);
}

TEST_CASE("Every WRIST_SAMPLE on the wire carries the hand its pose was sampled for", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenPull, 3, {}));

    std::map<XrHandEXT, int> seen;
    for (int i = 0; i < 20; ++i)
    {
        const auto frame = client.wait_for(protocol::FrameType::WristSample);
        REQUIRE(frame.has_value());
        REQUIRE(frame->header.channel_id == 3);
        const protocol::WristSample sample = protocol::decode_wrist_sample(frame->payload);
        INFO("wire hand " << side(sample.hand) << ", pose " << pose_text(sample.sample.pose));
        REQUIRE(sample.sample.valid);
        REQUIRE(sample.sample.tracked);
        REQUIRE(same_pose(sample.sample.pose, fake_wrist_pose(sample.hand)));
        ++seen[sample.hand];
    }
    REQUIRE(seen[XR_HAND_LEFT_EXT] >= 5);
    REQUIRE(seen[XR_HAND_RIGHT_EXT] >= 5);
}

TEST_CASE("The aim-to-wrist offsets declared in HELLO reach the bridge's wrist source unchanged",
          "[remote_device_bridge][unit]")
{
    // Non-default and different on every component, so a lost, swapped or altered offset changes the text.
    const core::WristTrackingSourceConfig wrist{
        .mode = core::WristTrackingSourceMode::Controller,
        .left_aim_to_wrist = { { -0.5f, 0.5f, -0.5f, 0.5f }, { -0.0625f, 0.125f, -0.25f } },
        .right_aim_to_wrist = { { 0.25f, -0.75f, 0.5f, 0.125f }, { 0.375f, -0.1875f, 0.03125f } }
    };
    REQUIRE(wrist_config_text(wrist) != wrist_config_text({}));

    BridgeProcess bridge;
    RawClient client(bridge.port(), true, wrist);
    REQUIRE(accepted(client));
    REQUIRE(bridge.wait_log("wrist source " + wrist_config_text(wrist) + "\n"));
    REQUIRE(bridge.count("wrist source ") == 1);
}

TEST_CASE("With --clock-source=one-way the bridge never PINGs and streams on the one-way offset",
          "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.clock_source = remote_device_bridge::ClockSource::OneWay;
    BridgeProcess bridge(options);
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_RIGHT_EXT)));
    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push hand right"));

    // Past the PING burst and the 2 s PONG timeout.
    REQUIRE_FALSE(client.wait_for(protocol::FrameType::Ping, Ms(2500)).has_value());
    REQUIRE(client.received(protocol::FrameType::Ping).empty());
    REQUIRE(bridge.count("clock: no PONG") == 0);
}

TEST_CASE("A client that never answers PING gets 10 PINGs at 50 ms, one at 1 Hz, then one-way",
          "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE_FALSE(client.wait_for(protocol::FrameType::Error, Ms(3000)).has_value());

    const std::vector<int64_t>& pings = client.received(protocol::FrameType::Ping);
    REQUIRE(pings.size() == 11);
    for (size_t i = 1; i < 10; ++i)
    {
        INFO("gap " << i << ": " << (pings[i] - pings[i - 1]) / kMs << " ms");
        REQUIRE(pings[i] - pings[i - 1] > 30 * kMs);
        REQUIRE(pings[i] - pings[i - 1] < 90 * kMs);
    }
    REQUIRE(pings[10] - pings[9] > 900 * kMs);
    REQUIRE(pings[10] - pings[9] < 1100 * kMs);
    REQUIRE(bridge.count("clock: no PONG, falling back to one-way") == 1);
}

TEST_CASE("The 5 s status line carries age, RTT, offset and clock", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    auto client = connect(bridge.port(), "status");
    auto left = client->create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    {
        Streamer streaming(*left);
        REQUIRE(bridge.wait_log(" 5s: ", 1, Ms(8000)));
    }
    const std::string log = bridge.log();
    const std::regex pattern(
        "\\[bridge c1\\] 5s: rx hand=[0-9]+ schema=0 \\| applied=[0-9]+ coalesced=[0-9]+ "
        "stale=[0-9]+ queue_max=[0-9]+ \\| tx wrist=[1-9][0-9]* \\| age_ms p50=-?[0-9.]+ "
        "p99=-?[0-9.]+ max=-?[0-9.]+ \\| rtt_ms min=[0-9.]+ last=[0-9.]+ \\| "
        "offset_ms=-?[0-9.]+ clock=two-way\n");
    std::smatch match;
    REQUIRE(std::regex_search(log, match, pattern));
}

TEST_CASE("A sample time near INT64_MIN gives a clamped age, not an overflowed one", "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.stats_period = Ms(200);
    BridgeProcess bridge(options);
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));

    // The age is now minus the mapped time; with a time this far in the past it saturates at INT64_MAX instead of
    // wrapping to a negative age.
    REQUIRE(client.send_hand_sample(1, std::numeric_limits<int64_t>::min() + 1));
    REQUIRE(bridge.wait_log("stale=1 "));
    const std::string log = bridge.log();
    std::smatch match;
    REQUIRE(std::regex_search(log, match, std::regex("stale=1 [^\n]* age_ms p50=[^ ]+ p99=[^ ]+ max=(-?[0-9.]+)")));
    INFO(match[0].str());
    CHECK(std::stod(match[1].str()) > 0);
}

TEST_CASE("The stats CSV has one row per pushed sample of every channel", "[remote_device_bridge][unit]")
{
    const std::filesystem::path csv =
        std::filesystem::temp_directory_path() / ("bridge_channels_" + std::to_string(getpid()) + ".csv");
    BridgeOptions options;
    options.stats_csv = csv.string();
    size_t pushed_hand = 0;
    size_t pushed_schema = 0;
    {
        BridgeProcess bridge(options);
        RawClient client(bridge.port());
        REQUIRE(accepted(client));
        REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_RIGHT_EXT)));
        REQUIRE(client.send(
            protocol::FrameType::OpenSchema, 2, protocol::encode_open_schema(schema_config("tactile", 64))));
        REQUIRE(bridge.wait_log("open schema tactile"));
        for (int i = 0; i < 20; ++i)
        {
            REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
            REQUIRE(client.send_schema_sample(2, 16, core::os_monotonic_now_ns(), 0));
            std::this_thread::sleep_for(Ms(5));
        }
        REQUIRE(bridge.wait_log("push schema tactile", 1));
        client.disconnect();
        REQUIRE(bridge.wait_log("session closed"));
        pushed_hand = bridge.count("push hand right");
        pushed_schema = bridge.count("push schema tactile");
    }
    std::ifstream in(csv);
    std::string header;
    std::getline(in, header);
    std::map<std::string, size_t> rows; // channel -> rows
    size_t hand_rows_with_curl = 0;
    for (std::string line; std::getline(in, line);)
    {
        std::vector<std::string> fields;
        std::stringstream split(line);
        for (std::string field; std::getline(split, field, ',');)
        {
            fields.push_back(field);
        }
        if (line.back() == ',')
        {
            fields.emplace_back();
        }
        REQUIRE(fields.size() == 8);
        ++rows[fields[5]];
        hand_rows_with_curl += fields[5] == "hand_right" && !fields[7].empty() ? 1 : 0;
    }
    std::filesystem::remove(csv);
    CHECK(header + "\n" == remote_device_bridge::SampleCsv::kHeader);
    CHECK(pushed_hand > 0);
    CHECK(pushed_schema > 0);
    CHECK(rows["hand_right"] == pushed_hand);
    CHECK(rows["schema:tactile"] == pushed_schema);
    CHECK(rows.size() == 2);
    CHECK(hand_rows_with_curl == pushed_hand);
}

TEST_CASE("A pushed sample stamped near INT64_MIN gets a clamped age in the stats CSV", "[remote_device_bridge][unit]")
{
    const std::filesystem::path csv =
        std::filesystem::temp_directory_path() / ("bridge_age_" + std::to_string(getpid()) + ".csv");
    BridgeOptions options;
    options.max_sample_age = std::nullopt; // pushed, not dropped as stale, so a CSV row is written
    options.stats_csv = csv.string();
    {
        BridgeProcess bridge(options);
        RawClient client(bridge.port());
        REQUIRE(accepted(client));
        REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
        REQUIRE(bridge.wait_log("open hand left"));
        REQUIRE(client.send_hand_sample(1, std::numeric_limits<int64_t>::min() + 1));
        REQUIRE(bridge.wait_log("push hand left"));
    }
    // Columns: SampleCsv::kHeader.
    std::ifstream in(csv);
    std::string line;
    std::string row;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.front() != 'p')
        {
            row = line;
        }
    }
    std::filesystem::remove(csv);
    INFO(row);
    std::vector<std::string> fields;
    std::stringstream split(row);
    for (std::string field; std::getline(split, field, ',');)
    {
        fields.push_back(field);
    }
    REQUIRE(fields.size() == 8);
    CHECK(std::stod(fields[4]) > 0);
}

TEST_CASE("A client sending faster than the bridge pushes keeps one queued sample per channel",
          "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_sample_age = std::nullopt; // every sample that is not coalesced is pushed
    options.stats_period = Ms(200);
    g_fake.push_delay_ms = 20; // a slow OpenXR push
    BridgeProcess bridge(options);
    g_fake.push_delay_ms = 0;

    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 2, protocol::encode_open_hand(XR_HAND_RIGHT_EXT)));
    REQUIRE(bridge.wait_log("open hand right"));

    // As fast as the socket takes them: far more than the 20 ms push can apply.
    constexpr uint64_t kSamples = 4000;
    for (uint64_t i = 0; i < kSamples; ++i)
    {
        REQUIRE(client.send_hand_sample(static_cast<uint16_t>(1 + i % 2), core::os_monotonic_now_ns()));
    }
    REQUIRE(wait_until([&] { return status_sum(bridge.log(), "rx hand") == kSamples; }, Ms(15000)));
    const std::string log = bridge.log();
    REQUIRE(log.find(" queue_max=") != std::string::npos); // so a missing field cannot read as an empty queue
    const uint64_t applied = status_sum(log, "applied");
    INFO("queue_max " << queue_max(log) << ", applied " << applied << ", coalesced " << status_sum(log, "coalesced"));
    // At most one sample per channel plus the odd control frame (heartbeats) ever waits.
    CHECK(queue_max(log) <= 6);
    CHECK(status_sum(log, "coalesced") == kSamples - applied);
    CHECK(applied < kSamples / 10);
}

TEST_CASE("A client reconnecting right after the only client left is admitted", "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_clients = 1;
    BridgeProcess bridge(options);

    for (int trial = 0; trial < 5; ++trial)
    {
        INFO("trial " << trial);
        // Admitted once the previous trial's child is gone (it may still be closing).
        std::unique_ptr<RawClient> first;
        REQUIRE(wait_until(
            [&]
            {
                first = std::make_unique<RawClient>(bridge.port());
                return accepted(*first);
            }));
        first.reset();
        // Every child has exited; the bridge may not have reaped them yet. Connect at once.
        REQUIRE(wait_until(
            [&]
            {
                const std::vector<pid_t> children = children_of(bridge.pid());
                return std::none_of(children.begin(), children.end(), running);
            },
            Ms(5000)));
        RawClient second(bridge.port());
        CHECK(accepted(second));
    }
}

TEST_CASE("Running out of descriptors in the accept loop does not end the bridge", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient first(bridge.port());
    REQUIRE(accepted(first));
    REQUIRE(first.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(first.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push hand left"));

    // Lower the bridge process's soft descriptor limit to its lowest free descriptor: its next accept4 fails EMFILE.
    int lowest_free = 0;
    while (std::filesystem::exists("/proc/" + std::to_string(bridge.pid()) + "/fd/" + std::to_string(lowest_free)))
    {
        ++lowest_free;
    }
    rlimit previous{};
    REQUIRE(prlimit(bridge.pid(), RLIMIT_NOFILE, nullptr, &previous) == 0);
    rlimit lowered = previous;
    lowered.rlim_cur = static_cast<rlim_t>(lowest_free);
    REQUIRE(prlimit(bridge.pid(), RLIMIT_NOFILE, &lowered, nullptr) == 0);

    RawClient second(bridge.port()); // queued: the bridge cannot accept it yet
    const bool logged = bridge.wait_log("Too many open files; still accepting");
    std::this_thread::sleep_for(std::chrono::milliseconds{ 600 }); // a few more failed accepts, not more warnings
    const bool parent_alive = running(bridge.pid()); // not waitpid: that would reap it under ~BridgeProcess
    const bool restored = prlimit(bridge.pid(), RLIMIT_NOFILE, &previous, nullptr) == 0;
    REQUIRE(restored);
    REQUIRE(logged);
    REQUIRE(parent_alive);

    // Once descriptors are free again the queued client gets through, and the first is still served.
    REQUIRE(accepted(second));
    REQUIRE(first.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push hand left", 2));
    CHECK(bridge.count("still accepting") == 1);
}

TEST_CASE("A schema sample the plugin session rejects refuses that channel only", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenSchema, 1, protocol::encode_open_schema(schema_config("small", 64))));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 2, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));

    REQUIRE(client.send_schema_sample(1, 1000, core::os_monotonic_now_ns(), 0));
    const auto error = client.wait_for(protocol::FrameType::Error);
    REQUIRE(error.has_value());
    CHECK(error->header.channel_id == 1);
    CHECK_THAT(protocol::decode_error(error->payload),
               Catch::Matchers::ContainsSubstring("exceeds max_flatbuffer_size (64 bytes); channel refused"));

    // The session and its hand channel go on; the refused schema channel was closed.
    REQUIRE(client.send_hand_sample(2, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push hand left"));
    CHECK(bridge.count("close schema small") == 1);
    CHECK(bridge.count("closing connection") == 0);
}

TEST_CASE("A HELLO without an app name gets the bridge's default app name", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient client(bridge.port(), false);
    protocol::Hello hello; // app_name empty
    REQUIRE(client.send(protocol::FrameType::Hello, protocol::kSessionChannelId, protocol::encode_hello(hello)));
    REQUIRE(accepted(client));
    REQUIRE(bridge.wait_log("session open app=remote_device_bridge\n"));
}

TEST_CASE("A malformed first frame is refused as malformed, not as missing", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    std::vector<uint8_t> bad_magic = protocol::encode_frame(protocol::FrameType::Hello, protocol::kSessionChannelId, {});
    bad_magic[0] ^= 0xFF;
    std::vector<uint8_t> too_long = protocol::encode_frame(protocol::FrameType::Hello, protocol::kSessionChannelId, {});
    const uint32_t over_limit = protocol::kMaxPayloadSize + 1;
    for (size_t i = 0; i < sizeof(over_limit); ++i)
    {
        too_long[protocol::kPayloadSizeOffset + i] = static_cast<uint8_t>(over_limit >> (8 * i));
    }
    for (const std::vector<uint8_t>& frame : { bad_magic, too_long })
    {
        auto transport =
            std::make_unique<TcpTransport>(TcpSocket::connect(Endpoint{ "127.0.0.1", bridge.port() }, kWait));
        REQUIRE(transport->send(frame.data(), frame.size()));
        std::vector<uint8_t> bytes;
        REQUIRE(transport->receive(bytes, kWait) == ReceiveResult::Ok);
        const protocol::Frame ack = protocol::split_frame(std::move(bytes));
        REQUIRE(ack.header.type == protocol::FrameType::HelloAck);
        CHECK(protocol::decode_hello_ack(ack.payload).reason ==
              "bad HELLO (malformed frame: bad magic or payload over the size limit)");
    }
}

TEST_CASE("Killing the bridge process stops the child serving its client", "[remote_device_bridge][unit]")
{
    BridgeProcess bridge;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));
    const pid_t child = bridge.client_pid("raw");
    REQUIRE(child > 0);

    REQUIRE(kill(bridge.pid(), SIGKILL) == 0);
    const bool stopped = wait_until([&] { return !running(child); }, Ms(3000));
    if (!stopped)
    {
        kill(child, SIGKILL); // leave no orphan behind
    }
    CHECK(stopped);
}

TEST_CASE("A client flooding control frames during a slow push loses its session; its neighbour keeps streaming",
          "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_clients = 2;
    options.max_sample_age = std::nullopt;
    options.stats_period = Ms(200);
    g_fake.left_push_delay_ms = 2000; // the flooder's push; the neighbour's right hand pushes at once
    BridgeProcess bridge(options);
    g_fake.left_push_delay_ms = 0;

    RawClient neighbour(bridge.port());
    REQUIRE(accepted(neighbour));
    REQUIRE(neighbour.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_RIGHT_EXT)));
    REQUIRE(bridge.wait_log("open hand right"));
    RawClient flooder(bridge.port());
    // std::jthread: a failed REQUIRE below stops and joins the writers (declared after the clients they use) instead of
    // destroying a joinable std::thread (std::terminate).
    std::jthread streaming(
        [&](const std::stop_token& stop)
        {
            while (!stop.stop_requested() && neighbour.send_hand_sample(1, core::os_monotonic_now_ns()))
            {
                std::this_thread::sleep_for(Ms(10));
            }
        });

    REQUIRE(accepted(flooder));
    REQUIRE(flooder.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));
    REQUIRE(flooder.send_hand_sample(1, core::os_monotonic_now_ns())); // starts the 2 s push
    std::jthread flood(
        [&](const std::stop_token& stop)
        {
            while (!stop.stop_requested() && flooder.send(protocol::FrameType::Heartbeat, protocol::kSessionChannelId, {}))
            {
            }
        });

    const auto error = flooder.wait_for(protocol::FrameType::Error, Ms(8000));
    const size_t right_pushes_at_error = bridge.count("push hand right");
    wait_until([&] { return bridge.count("push hand right") > right_pushes_at_error; }, kWait);
    const size_t right_pushes_later = bridge.count("push hand right");
    flooder.disconnect(); // ends the flood's last send
    flood.request_stop();
    flood.join();
    streaming.request_stop();
    streaming.join();

    // The flooder is the second connection. Its last status line, logged as its session ends, covers the push.
    const std::string log = bridge.log();
    std::vector<uint64_t> flooder_queue_max;
    const std::regex line("\\[bridge c2\\] [^\n]* queue_max=([0-9]+)");
    for (std::sregex_iterator it(log.begin(), log.end(), line), end; it != end; ++it)
    {
        flooder_queue_max.push_back(std::stoull((*it)[1]));
    }
    INFO("flooder queue_max per status line: " << Catch::Detail::stringify(flooder_queue_max) << ", right pushes "
                                               << right_pushes_at_error << " -> " << right_pushes_later);
    REQUIRE_FALSE(flooder_queue_max.empty());
    CHECK(*std::max_element(flooder_queue_max.begin(), flooder_queue_max.end()) <= 4096);
    REQUIRE(error.has_value());
    CHECK(error->header.channel_id == protocol::kSessionChannelId);
    CHECK(protocol::decode_error(error->payload) ==
          "too many frames queued: more than 4096 waiting while the bridge is busy");
    CHECK(right_pushes_later > right_pushes_at_error); // the neighbour kept streaming
    CHECK(bridge.count("closing connection") == 1); // only the flooder's session ended
}

TEST_CASE("A client parking more than 64 MiB of frames during a slow push loses its session",
          "[remote_device_bridge][unit]")
{
    g_fake = {};
    g_fake.first_push_delay_ms = 1500; // holds the run thread while the frames below queue up
    BridgeProcess bridge;
    g_fake.first_push_delay_ms = 0;
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));
    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push start hand left")); // the run thread holds the sample, the queue is empty

    // Frames of the largest size, on channels of their own so none coalesces: four fill the 64 MiB exactly, the fifth
    // passes it, while the frame count stays far below 4096.
    constexpr size_t kLargest = protocol::kMaxPayloadSize - protocol::kSchemaSampleFixedSize;
    int sent = 0;
    for (uint16_t id = 100; id < 108; ++id)
    {
        if (!client.send_schema_sample(id, kLargest, 1, 1))
        {
            break;
        }
        ++sent;
    }
    const auto error = client.wait_for(protocol::FrameType::Error, Ms(8000));
    INFO("frames sent before the bridge stopped reading: " << sent << "\nbridge log:\n" << bridge.log());
    REQUIRE(error.has_value());
    CHECK(error->header.channel_id == protocol::kSessionChannelId);
    CHECK(protocol::decode_error(error->payload) ==
          "too many bytes queued: more than 67108864 bytes of frames waiting while the bridge is busy");
    CHECK(bridge.count("closing connection") == 1);
}

TEST_CASE("The best one-way clock sample of coalesced samples still reaches the offset", "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.clock_source = remote_device_bridge::ClockSource::OneWay;
    options.max_sample_age = std::nullopt;
    options.stats_period = Ms(200);
    g_fake.first_push_delay_ms = 1000;
    BridgeProcess bridge(options);
    g_fake.first_push_delay_ms = 0;

    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(bridge.wait_log("open hand left"));
    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns())); // its push takes 1 s
    REQUIRE(bridge.wait_log("push start hand left"));

    // While the push runs: a sample stamped 100 ms in the future (one-way offset -100 ms, the best any frame gives),
    // then two ordinary ones on the same channel. Both earlier samples are coalesced; only the last is pushed.
    const int64_t now_ns = core::os_monotonic_now_ns();
    REQUIRE(client.send_hand_sample_sent_at(1, now_ns, now_ns + 100 * kMs));
    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push hand left", 2));
    REQUIRE(wait_until([&] { return status_sum(bridge.log(), "coalesced") == 2; }, kWait));
    REQUIRE(wait_until([&] { return bridge.count("clock=one-way") >= 2; }, kWait));

    const std::string log = bridge.log();
    double min_offset_ms = 0.0;
    const std::regex offset("offset_ms=(-?[0-9.]+) clock=one-way");
    for (std::sregex_iterator it(log.begin(), log.end(), offset), end; it != end; ++it)
    {
        min_offset_ms = std::min(min_offset_ms, std::stod((*it)[1]));
    }
    INFO("lowest offset_ms on the status lines: " << min_offset_ms);
    CHECK(min_offset_ms < -90.0);
}

TEST_CASE("A bridge that fails to start leaves no process and no log behind", "[remote_device_bridge][unit]")
{
    // The bridge's log goes to a temp directory of this test's own (TMPDIR, read by temp_directory_path()), so bridges
    // of tests running in parallel cannot change what is found there.
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("remote_device_bridge_start_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    struct TmpDir
    {
        std::filesystem::path dir;
        std::optional<std::string> previous;
        explicit TmpDir(std::filesystem::path path) : dir(std::move(path))
        {
            if (const char* value = std::getenv("TMPDIR"))
            {
                previous = value;
            }
            setenv("TMPDIR", dir.c_str(), 1);
        }
        ~TmpDir()
        {
            if (previous)
            {
                setenv("TMPDIR", previous->c_str(), 1);
            }
            else
            {
                unsetenv("TMPDIR");
            }
            std::error_code ignored;
            std::filesystem::remove_all(dir, ignored);
        }
    } tmp(dir);

    BridgeOptions invalid;
    invalid.max_clients = 0; // BridgeServer refuses it, so the bridge never reports a port
    REQUIRE_THROWS_AS(BridgeProcess(invalid), std::runtime_error);
    CHECK(children_of(getpid()).empty()); // reaped, not a zombie
    CHECK(std::filesystem::is_empty(dir));
}

TEST_CASE("Killing the bridge process ends each child within 1 s, even one blocked in the session factory or a push",
          "[remote_device_bridge][unit]")
{
    // The children inherit the bridge's SIGTERM handler, which only sets the stop flag; a child blocked in the session
    // factory (an OpenXR session waiting for a headset) or inside a push never looks at it.
    SECTION("blocked in the session factory")
    {
        g_fake.session_create_delay_ms = 20000;
    }
    SECTION("blocked in a push")
    {
        g_fake.first_push_delay_ms = 20000;
    }
    SECTION("streaming")
    {
    }
    const bool blocked_in_factory = g_fake.session_create_delay_ms > 0;
    BridgeProcess bridge;
    g_fake = {};
    std::optional<RawClient> client(std::in_place, bridge.port());
    pid_t child = 0;
    if (blocked_in_factory)
    {
        REQUIRE(bridge.wait_log("creating plugin session"));
        REQUIRE(wait_until([&] { return children_of(bridge.pid()).size() == 1; }));
        child = children_of(bridge.pid()).front();
    }
    else
    {
        REQUIRE(accepted(*client));
        REQUIRE(client->send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
        REQUIRE(bridge.wait_log("open hand left"));
        REQUIRE(client->send_hand_sample(1, core::os_monotonic_now_ns()));
        REQUIRE(bridge.wait_log("push start hand left"));
        child = bridge.client_pid("raw");
    }
    REQUIRE(child > 0);

    REQUIRE(kill(bridge.pid(), SIGKILL) == 0);
    const auto killed = std::chrono::steady_clock::now();
    const bool gone = wait_until([&] { return !running(child); }, Ms(1000));
    const auto took = std::chrono::duration_cast<Ms>(std::chrono::steady_clock::now() - killed);
    if (!gone)
    {
        kill(child, SIGKILL); // leave no orphan behind
    }
    INFO("child " << child << (gone ? " ended after " : " still running after ") << took.count() << " ms");
    CHECK(gone);
    client.reset();

    // A new bridge and a new client own the same hand.
    BridgeProcess next;
    RawClient again(next.port());
    REQUIRE(accepted(again));
    REQUIRE(again.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    CHECK(next.wait_log("open hand left"));
    CHECK(next.count("refused") == 0);
}

TEST_CASE("The reader's idle HEARTBEAT does not delay the receive time of the frame before it",
          "[remote_device_bridge][unit]")
{
    // The run thread is held in a push, so the reader sends the idle HEARTBEATs; each is held 600 ms after it is
    // written (a link slow to drain). The PONG arrives while the first is held and is read right after; the second
    // HEARTBEAT follows it. The PONG's receive time (t4) must be taken before that send.
    // The push ends before the bridge gives up on PONGs (2 s after HELLO_ACK) and after the second hold has begun.
    g_fake.first_push_delay_ms = 1500;
    g_fake.reader_heartbeat_hold_ms = 600;
    BridgeProcess bridge;
    g_fake = {};
    RawClient client(bridge.port(), false); // no HEARTBEAT thread: the client sends only what the test sends
    protocol::Hello hello;
    hello.app_name = "pong";
    hello.requirements = { .hand_tracking_push = true };
    REQUIRE(client.send(protocol::FrameType::Hello, protocol::kSessionChannelId, protocol::encode_hello(hello)));
    REQUIRE(accepted(client));
    const auto ping = client.wait_for(protocol::FrameType::Ping);
    REQUIRE(ping.has_value());
    const int64_t ping_received_ns = core::os_monotonic_now_ns();
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push start hand left"));

    REQUIRE(client.wait_for(protocol::FrameType::Heartbeat, Ms(2000)).has_value()); // the first idle HEARTBEAT
    REQUIRE(client.send(protocol::FrameType::Pong, protocol::kSessionChannelId,
                        protocol::encode_pong(protocol::Pong{ ping->header.t_send_monotonic_ns, ping_received_ns })));
    REQUIRE(bridge.wait_log("first PONG", 1, Ms(6000)));

    const std::string log = bridge.log();
    std::smatch match;
    REQUIRE(std::regex_search(log, match, std::regex("first PONG, rtt_ms=([0-9.e+-]+)")));
    const double rtt_ms = std::stod(match[1]);
    // The PONG waited in the socket while the first HEARTBEAT was held (up to 600 ms); the second hold must not count.
    INFO("rtt_ms=" << rtt_ms);
    CHECK(rtt_ms < 900.0);
}

TEST_CASE("Frames the run thread has taken but not applied yet count against the 64 MiB bound",
          "[remote_device_bridge][unit]")
{
    BridgeOptions options;
    options.max_schema_bytes = protocol::kMaxPayloadSize;
    options.max_sample_age = std::nullopt;
    g_fake.first_push_delay_ms = 1500; // the hand push holds the run thread while three schema samples queue
    g_fake.schema_push_delay_ms = 1500; // then the first of them holds it while three more arrive
    BridgeProcess bridge(options);
    g_fake = {};
    RawClient client(bridge.port());
    REQUIRE(accepted(client));
    constexpr size_t kLargest = protocol::kMaxPayloadSize - protocol::kSchemaSampleFixedSize; // 16 MiB of payload
    REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
    for (uint16_t id = 100; id < 106; ++id)
    {
        REQUIRE(client.send(protocol::FrameType::OpenSchema, id,
                            protocol::encode_open_schema(schema_config("s" + std::to_string(id), kLargest))));
    }
    REQUIRE(bridge.wait_log("open schema s105"));
    REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
    REQUIRE(bridge.wait_log("push start hand left"));
    for (uint16_t id = 100; id < 103; ++id)
    {
        REQUIRE(client.send_schema_sample(id, kLargest, 1, 1));
    }
    // 48 MiB taken in one batch; the run thread is inside the first schema push.
    REQUIRE(bridge.wait_log("push start schema s100", 1, Ms(8000)));
    int sent = 0;
    for (uint16_t id = 103; id < 106 && client.send_schema_sample(id, kLargest, 1, 1); ++id)
    {
        ++sent;
    }
    const auto error = client.wait_for(protocol::FrameType::Error, Ms(8000));
    INFO("samples sent while the batch was applied: " << sent << "\nbridge log:\n" << bridge.log());
    REQUIRE(error.has_value());
    CHECK(error->header.channel_id == protocol::kSessionChannelId);
    CHECK(protocol::decode_error(error->payload) ==
          "too many bytes queued: more than 67108864 bytes of frames waiting while the bridge is busy");
}

TEST_CASE("A client process exits 1 when its session ends on an error, 0 when the client leaves",
          "[remote_device_bridge][unit]")
{
    std::string expected;
    std::optional<BridgeProcess> bridge;
    SECTION("a push fails")
    {
        g_fake.hand_push_throws = true;
        bridge.emplace();
        g_fake = {};
        RawClient client(bridge->port());
        REQUIRE(accepted(client));
        REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
        REQUIRE(client.send_hand_sample(1, core::os_monotonic_now_ns()));
        REQUIRE(client.wait_for(protocol::FrameType::Error).has_value());
        expected = "exited (status 1)";
    }
    SECTION("the session factory fails")
    {
        g_fake.session_throws_std_for = "raw";
        bridge.emplace();
        g_fake = {};
        RawClient client(bridge->port());
        REQUIRE_FALSE(accepted(client));
        expected = "exited (status 1)";
    }
    SECTION("the client leaves")
    {
        bridge.emplace();
        RawClient client(bridge->port());
        REQUIRE(accepted(client));
        REQUIRE(client.send(protocol::FrameType::OpenHand, 1, protocol::encode_open_hand(XR_HAND_LEFT_EXT)));
        REQUIRE(bridge->wait_log("open hand left"));
        expected = "exited (status 0)";
    }
    SECTION("a channel is refused, then the client leaves")
    {
        bridge.emplace();
        RawClient client(bridge->port());
        REQUIRE(accepted(client));
        REQUIRE(client.send(
            protocol::FrameType::OpenSchema, 2, protocol::encode_open_schema(schema_config("too_big", 1u << 20))));
        REQUIRE(client.wait_for(protocol::FrameType::Error).has_value());
        expected = "exited (status 0)";
    }
    const bool exited = bridge->wait_log("exited (status");
    INFO("bridge log:\n" << bridge->log());
    REQUIRE(exited);
    CHECK(bridge->count(expected) == 1);
}

TEST_CASE("A child is stopped and reaped even when the bridge fails right after forking it",
          "[remote_device_bridge][unit]")
{
    // The bridge's first allocation after fork() throws, so run() ends on std::bad_alloc while the child already serves
    // the client. The child must be one the stop path knows about: SIGTERMed, reaped and logged.
    g_fake.fail_alloc_after_fork = true;
    BridgeProcess bridge;
    g_fake = {};
    RawClient client(bridge.port());
    REQUIRE(bridge.wait_log("bridge failed: std::bad_alloc"));
    INFO("bridge log:\n" << bridge.log());
    CHECK(bridge.count("[bridge] client pid ") == 1); // "client pid <pid> exited (...)"
}
