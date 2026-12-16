// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/remote_device_bridge/bridge_server.hpp"

#include "client_session.hpp"
#include "hand_owners.hpp"
#include "inc/remote_device_bridge/latency_stats.hpp"

#include <log_bridge/logger.hpp>
#include <oxr_utils/os_time.hpp>
#include <remote_plugin_session/protocol_frame.hpp>
#include <remote_plugin_session/protocol_payloads.hpp>
#include <remote_plugin_session/tcp_transport.hpp>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <tcp/tcp_socket.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace remote_device_bridge
{

namespace
{

using remote_plugin_session::ITransport;
using remote_plugin_session::ReceiveResult;
namespace protocol = remote_plugin_protocol;

std::shared_ptr<spdlog::logger> logger()
{
    return isaaccapture::Logger::get("isaaccapture.plugins.remote_device_bridge.BridgeServer");
}

constexpr std::chrono::milliseconds kAcceptPoll{ 200 };
//! A refused client gets "bridge full" at once, then the connection lingers this long so the ACK is delivered and a
//! late HELLO is read, not reset.
constexpr std::chrono::milliseconds kLingerWait{ 1000 };
//! Refusal children alive at once; past this a refused client gets a best-effort ACK and an immediate close.
constexpr size_t kMaxRefusing = 16;
constexpr std::chrono::milliseconds kReapPoll{ 100 };
constexpr std::chrono::seconds kStopGrace{ 3 };

} // namespace

void detail::HandOwnersUnmap::operator()(HandOwners* owners) const noexcept
{
    munmap(owners, sizeof(HandOwners));
}

namespace
{

//! HELLO_ACK "bridge full"; false when the send failed.
bool send_bridge_full_ack(ITransport& client)
{
    std::vector<uint8_t> ack =
        protocol::encode_frame(protocol::FrameType::HelloAck, protocol::kSessionChannelId,
                               protocol::encode_hello_ack(protocol::HelloAck{ false, "bridge full" }));
    protocol::stamp_header(ack, 0, core::os_monotonic_now_ns());
    return client.send(ack.data(), ack.size());
}

//! Runs in a refusal child: HELLO_ACK first, then read until the client hangs up (it does once it reads the
//! ACK) or kLingerWait passes, so the close is a FIN even when the HELLO arrives late.
void send_bridge_full(ITransport& client)
{
    if (!send_bridge_full_ack(client))
    {
        return;
    }
    const auto deadline = std::chrono::steady_clock::now() + kLingerWait;
    for (std::vector<uint8_t> bytes;;)
    {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (left <= std::chrono::milliseconds{ 0 })
        {
            return;
        }
        const ReceiveResult result = client.receive(bytes, left);
        if (result == ReceiveResult::Closed || result == ReceiveResult::Malformed)
        {
            return;
        }
    }
}

//! Called first in a forked child: the child gets SIGKILL when the thread that forked it exits, which is the bridge
//! process dying while run() is on its main thread, so no child keeps serving a client, and holding its hand, after a
//! SIGKILLed parent. Not SIGTERM: the child inherits the bridge's handler, which only sets the stop flag, and a child
//! blocked in the session factory or inside a push would not look at it. A graceful stop still sends SIGTERM first
//! (stop_and_reap_all). False when `parent` is already gone (it died between fork() and here); the child must then
//! exit.
bool follow_parent(pid_t parent)
{
    return prctl(PR_SET_PDEATHSIG, SIGKILL) == 0 && getppid() == parent;
}

double uptime_s(std::chrono::steady_clock::time_point started)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

} // namespace

struct BridgeServer::ClientRecord
{
    uint32_t id = 0;
    std::chrono::steady_clock::time_point started;
    pid_t pid = 0;
    bool refusal = false; //!< only sends "bridge full"; not counted against --max-clients
};

BridgeServer::BridgeServer(BridgeOptions options, SessionFactory session_factory)
    : m_options(std::move(options)), m_session_factory(std::move(session_factory))
{
    if (!m_session_factory)
    {
        throw std::invalid_argument("BridgeServer requires a session factory");
    }
    if (m_options.max_clients <= 0 || (m_options.max_sample_age && m_options.max_sample_age->count() <= 0))
    {
        throw std::invalid_argument("BridgeOptions: max_clients and max_sample_age must be positive");
    }
    if (m_options.max_schema_bytes == 0)
    {
        throw std::invalid_argument("BridgeOptions: max_schema_bytes must be positive");
    }
    m_listener = core::TcpSocket::listen(m_options.listen, m_options.max_clients);
    if (m_options.stats_csv)
    {
        m_csv = std::make_unique<SampleCsv>(*m_options.stats_csv);
    }
    logger()->info(
        "remote_device_bridge listening on {}:{} (wrist {} Hz, process per client, max {}, max sample age {}, max "
        "schema {} bytes)",
        m_options.listen.host, m_listener.local_port(), detail::kWristRateHz, m_options.max_clients,
        m_options.max_sample_age ? std::to_string(m_options.max_sample_age->count()) + " ms" : std::string("off"),
        m_options.max_schema_bytes);
    logger()->info("remote_device_bridge clock={}{}",
                   m_options.clock_source == ClockSource::TwoWay ? "two-way" : "one-way",
                   m_options.stats_csv ? " stats-csv=" + *m_options.stats_csv : std::string());
    void* const shared =
        mmap(nullptr, sizeof(detail::HandOwners), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED)
    {
        throw std::runtime_error(std::string("mmap(hand owners): ") + std::strerror(errno));
    }
    m_hand_owners.reset(new (shared) detail::HandOwners());
}

BridgeServer::~BridgeServer() = default;

uint16_t BridgeServer::port() const
{
    return m_listener.local_port();
}

void BridgeServer::release_hands(const ClientRecord& client)
{
    for (size_t hand = 0; hand < m_hand_owners->owner.size(); ++hand)
    {
        m_hand_owners->release(hand, client.id);
    }
}

void BridgeServer::on_reaped(const ClientRecord& client, int status)
{
    if (client.refusal)
    {
        return;
    }
    release_hands(client);
    logger()->info("[bridge] client pid {} exited ({}) after {:g} s", client.pid,
                   WIFEXITED(status) ? "status " + std::to_string(WEXITSTATUS(status)) :
                                       "signal " + std::to_string(WTERMSIG(status)),
                   uptime_s(client.started));
}

void BridgeServer::reap_finished()
{
    for (auto it = m_clients.begin(); it != m_clients.end();)
    {
        int status = 0;
        const pid_t reaped = waitpid(it->pid, &status, WNOHANG);
        if (reaped == 0)
        {
            ++it;
            continue;
        }
        if (reaped < 0)
        {
            // The child is gone without a status (ECHILD); drop it so it stops counting against max_clients.
            logger()->warn("[bridge] waitpid(client pid {}) failed: {}", it->pid, std::strerror(errno));
            release_hands(*it);
        }
        else
        {
            on_reaped(*it, status);
        }
        it = m_clients.erase(it);
    }
}

void BridgeServer::stop_and_reap_all()
{
    for (const ClientRecord& client : m_clients)
    {
        kill(client.pid, SIGTERM);
    }
    // A child still inside the session factory (the OpenXR one waits for a headset) never sees the stop flag, so
    // the grace period ends in SIGKILL.
    const auto grace_end = std::chrono::steady_clock::now() + kStopGrace;
    for (const ClientRecord& client : m_clients)
    {
        int status = 0;
        pid_t reaped = waitpid(client.pid, &status, WNOHANG);
        while (reaped == 0)
        {
            if (std::chrono::steady_clock::now() >= grace_end)
            {
                logger()->warn("[bridge] client pid {} killed after {} s grace", client.pid, kStopGrace.count());
                kill(client.pid, SIGKILL);
                reaped = waitpid(client.pid, &status, 0);
                break;
            }
            std::this_thread::sleep_for(kReapPoll);
            reaped = waitpid(client.pid, &status, WNOHANG);
        }
        if (reaped == client.pid)
        {
            on_reaped(client, status);
        }
    }
    m_clients.clear();
}

void BridgeServer::admit_client(std::unique_ptr<ITransport> client, const std::string& peer, const std::atomic<bool>& stop)
{
    // A child that exited while the accept loop waited must not count against max_clients (a plugin reconnecting
    // right after it quit).
    reap_finished();
    const pid_t parent = getpid();
    const uint32_t id = ++m_accepted;
    const auto refusing = static_cast<size_t>(
        std::count_if(m_clients.begin(), m_clients.end(), [](const ClientRecord& c) { return c.refusal; }));
    const size_t active = m_clients.size() - refusing;
    if (active >= static_cast<size_t>(m_options.max_clients))
    {
        logger()->warn("[bridge] client {} refused: bridge full ({})", peer, active);
        if (refusing >= kMaxRefusing)
        {
            send_bridge_full_ack(*client);
            return;
        }
        // A child answers so the accept loop never waits on a slow client (the linger). Its record exists before the
        // fork, so nothing that throws after it can leave a child the stop path does not know about.
        m_clients.push_back(ClientRecord{ id, std::chrono::steady_clock::now(), 0, true });
        const pid_t pid = fork();
        if (pid == 0)
        {
            if (!follow_parent(parent))
            {
                _exit(1);
            }
            m_listener.close();
            try
            {
                send_bridge_full(*client);
            }
            catch (...)
            {
                // Nothing may unwind out of a child into the parent's code.
                logger()->error("[bridge] answering refused client {} failed: unknown exception", peer);
                logger()->flush();
                _exit(1);
            }
            _exit(0);
        }
        if (pid < 0)
        {
            m_clients.pop_back();
            logger()->error("[bridge] fork failed ({}); closing refused client {}", std::strerror(errno), peer);
            send_bridge_full_ack(*client);
            return;
        }
        m_clients.back().pid = pid;
        return;
    }

    // Recorded before the fork, as above: the pid is set before anything that can throw runs in the parent.
    m_clients.push_back(ClientRecord{ id, std::chrono::steady_clock::now(), 0 });
    const pid_t pid = fork();
    if (pid < 0)
    {
        m_clients.pop_back();
        logger()->error("[bridge] fork failed ({}); dropping client {}", std::strerror(errno), peer);
        return;
    }
    if (pid == 0)
    {
        if (!follow_parent(parent))
        {
            _exit(1);
        }
        m_listener.close();
        const bool ok =
            detail::serve_client(std::move(client), id, m_options, m_session_factory, *m_hand_owners, m_csv.get(), stop);
        // _exit skips stdio teardown: flush the logger's file sink and stdout first.
        logger()->flush();
        std::fflush(nullptr);
        _exit(ok ? 0 : 1);
    }
    m_clients.back().pid = pid;
    logger()->info("[bridge] client {} started (pid {}, c{})", peer, pid, id);
}

void BridgeServer::run(const std::atomic<bool>& stop)
{
    try
    {
        bool accept_failing = false;
        while (!stop.load())
        {
            reap_finished();
            std::string peer;
            std::unique_ptr<ITransport> client;
            try
            {
                client = remote_plugin_session::TcpTransport::accept(m_listener, kAcceptPoll, &peer);
            }
            catch (const core::TransientAcceptError& e)
            {
                // E.g. out of descriptors: the connection stays queued, so back off instead of spinning on it. Warned
                // once until a connection is taken again.
                if (!accept_failing)
                {
                    logger()->warn("[bridge] {}; still accepting", e.what());
                    accept_failing = true;
                }
                std::this_thread::sleep_for(kAcceptPoll);
                continue;
            }
            if (client)
            {
                accept_failing = false;
                admit_client(std::move(client), peer, stop);
            }
        }
    }
    catch (...)
    {
        // Whatever ends the accept loop, no child outlives it.
        stop_and_reap_all();
        throw;
    }
    stop_and_reap_all();
}

} // namespace remote_device_bridge
