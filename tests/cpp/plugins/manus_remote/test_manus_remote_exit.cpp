// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs the real manus_hand_plugin main() (over the stand-in ManusTracker, see CMakeLists.txt) against a bridge stand-in
// that speaks the wire protocol, and checks how the plugin ends.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <oxr_utils/os_time.hpp>
#include <remote_plugin_session/protocol_frame.hpp>
#include <remote_plugin_session/protocol_payloads.hpp>
#include <remote_plugin_session/tcp_transport.hpp>
#include <sys/wait.h>
#include <tcp/tcp_socket.hpp>

#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace remote_plugin_session;
namespace protocol = remote_plugin_protocol;

namespace
{

using Ms = std::chrono::milliseconds;
constexpr Ms kWait{ 5000 };

//! manus_hand_plugin (stand-in tracker) in a child process, its output in a temp file. The destructor kills and reaps
//! it if it is still running and removes the file.
class Plugin
{
public:
    explicit Plugin(const std::string& remote)
    {
        std::string path = (std::filesystem::temp_directory_path() / "manus_remote_test_XXXXXX").string();
        const int fd = mkstemp(path.data());
        REQUIRE(fd >= 0);
        m_log_path = path;
        const std::string arg = "--remote=" + remote;
        m_pid = fork();
        if (m_pid == 0)
        {
            dup2(fd, STDOUT_FILENO);
            dup2(fd, STDERR_FILENO);
            close(fd);
            execl(MANUS_STAND_IN_PATH, MANUS_STAND_IN_PATH, arg.c_str(), "--datasets=human", static_cast<char*>(nullptr));
            _exit(127);
        }
        close(fd);
        if (m_pid < 0)
        {
            std::filesystem::remove(m_log_path); // the destructor does not run for a constructor that throws
        }
        REQUIRE(m_pid > 0);
    }

    ~Plugin()
    {
        if (!m_status)
        {
            kill(m_pid, SIGKILL);
            waitpid(m_pid, nullptr, 0);
        }
        std::filesystem::remove(m_log_path);
    }

    Plugin(const Plugin&) = delete;
    Plugin& operator=(const Plugin&) = delete;

    pid_t pid() const
    {
        return m_pid;
    }

    //! The exit status once the process has ended within kWait.
    std::optional<int> wait_exit()
    {
        const auto deadline = std::chrono::steady_clock::now() + kWait;
        while (!m_status && std::chrono::steady_clock::now() < deadline)
        {
            int status = 0;
            if (waitpid(m_pid, &status, WNOHANG) == m_pid)
            {
                m_status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
                break;
            }
            std::this_thread::sleep_for(Ms(10));
        }
        return m_status;
    }

    std::string log() const
    {
        std::ifstream file(m_log_path);
        std::stringstream text;
        text << file.rdbuf();
        return text.str();
    }

private:
    std::string m_log_path;
    pid_t m_pid = -1;
    std::optional<int> m_status;
};

//! Accepts one plugin, answers its HELLO, and waits for its first HAND_SAMPLE.
std::unique_ptr<ITransport> accept_streaming_plugin(core::TcpSocket& listener)
{
    std::unique_ptr<ITransport> plugin = TcpTransport::accept(listener, kWait);
    REQUIRE(plugin);
    std::vector<uint8_t> bytes;
    REQUIRE(plugin->receive(bytes, kWait) == ReceiveResult::Ok);
    REQUIRE(protocol::split_frame(std::move(bytes)).header.type == protocol::FrameType::Hello);
    std::vector<uint8_t> ack = protocol::encode_frame(protocol::FrameType::HelloAck, protocol::kSessionChannelId,
                                                      protocol::encode_hello_ack(protocol::HelloAck{ true, "" }));
    protocol::stamp_header(ack, 0, core::os_monotonic_now_ns());
    REQUIRE(plugin->send(ack.data(), ack.size()));
    const auto deadline = std::chrono::steady_clock::now() + kWait;
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (plugin->receive(bytes, Ms(100)) == ReceiveResult::Ok &&
            protocol::split_frame(std::move(bytes)).header.type == protocol::FrameType::HandSample)
        {
            return plugin;
        }
    }
    FAIL("no HAND_SAMPLE from the plugin");
    return nullptr;
}

} // namespace

TEST_CASE("manus_hand_plugin --remote exits 1 with the reason when the bridge goes away mid-run",
          "[remote_device_bridge][manus][unit]")
{
    core::TcpSocket listener = core::TcpSocket::listen(core::Endpoint{ "127.0.0.1", 0 }, 1);
    Plugin plugin("127.0.0.1:" + std::to_string(listener.local_port()));
    std::unique_ptr<ITransport> bridge = accept_streaming_plugin(listener);

    bridge->shutdown(); // the bridge is gone; the plugin's next push fails
    const std::optional<int> status = plugin.wait_exit();
    INFO("plugin output:\n" << plugin.log());
    REQUIRE(status.has_value());
    CHECK(*status == 1);
    CHECK_THAT(
        plugin.log(), Catch::Matchers::ContainsSubstring(
                          "RemotePluginSession: the session with the bridge is lost: connection closed by the bridge"));
}

TEST_CASE("manus_hand_plugin --remote exits 0 on SIGTERM while the bridge is up", "[remote_device_bridge][manus][unit]")
{
    core::TcpSocket listener = core::TcpSocket::listen(core::Endpoint{ "127.0.0.1", 0 }, 1);
    Plugin plugin("127.0.0.1:" + std::to_string(listener.local_port()));
    std::unique_ptr<ITransport> bridge = accept_streaming_plugin(listener);

    REQUIRE(kill(plugin.pid(), SIGTERM) == 0);
    const std::optional<int> status = plugin.wait_exit();
    INFO("plugin output:\n" << plugin.log());
    REQUIRE(status.has_value());
    CHECK(*status == 0);
}
