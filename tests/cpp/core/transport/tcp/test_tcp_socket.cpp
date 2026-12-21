// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <tcp/tcp_socket.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <netdb.h>
#include <optional>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using core::Endpoint;
using core::RecvResult;
using core::TcpSocket;

// Throttle the syscall used by send_all so partial progress cannot hide a missed deadline.
thread_local bool g_trickle = false;
extern "C" ssize_t __real_sendmsg(int fd, const struct msghdr* message, int flags);

extern "C" ssize_t __wrap_sendmsg(int fd, const struct msghdr* message, int flags)
{
    if (!g_trickle)
    {
        return __real_sendmsg(fd, message, flags);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{ 1 });
    auto limited = *message;
    auto first = message->msg_iov[0];
    first.iov_len = std::min<size_t>(first.iov_len, 16);
    limited.msg_iov = &first;
    limited.msg_iovlen = 1;
    return __real_sendmsg(fd, &limited, flags);
}

namespace
{

constexpr std::chrono::milliseconds kWait{ 2000 };
constexpr std::chrono::milliseconds kShort{ 100 };

volatile std::sig_atomic_t g_alarm_ticks = 0;

extern "C" void count_alarm(int)
{
    g_alarm_ticks = g_alarm_ticks + 1;
}

//! Raises SIGALRM every `period` from an interval timer, with a handler installed without SA_RESTART, so a blocking
//! call on this thread fails with EINTR at each tick; g_alarm_ticks counts them from zero. A watchdog stops the timer
//! after `limit`, which turns a wait that restarts on every signal into a slow return instead of a hang. Never throws:
//! check armed(). Restores the previous handler and timer.
class PeriodicAlarm
{
public:
    PeriodicAlarm(std::chrono::microseconds period, std::chrono::milliseconds limit)
    {
        g_alarm_ticks = 0;
        struct sigaction action = {};
        action.sa_handler = count_alarm;
        sigemptyset(&action.sa_mask);
        m_handler_set = sigaction(SIGALRM, &action, &m_previous_action) == 0;

        itimerval tick{};
        tick.it_interval.tv_sec = static_cast<time_t>(period.count() / 1'000'000);
        tick.it_interval.tv_usec = static_cast<suseconds_t>(period.count() % 1'000'000);
        tick.it_value = tick.it_interval;
        m_timer_set = m_handler_set && setitimer(ITIMER_REAL, &tick, &m_previous_timer) == 0;

        // The watchdog thread starts with SIGALRM blocked, so the signal lands on this thread.
        sigset_t alarm;
        sigemptyset(&alarm);
        sigaddset(&alarm, SIGALRM);
        sigset_t previous_mask;
        if (!m_timer_set || pthread_sigmask(SIG_BLOCK, &alarm, &previous_mask) != 0)
        {
            return;
        }
        m_watchdog = std::thread(
            [this, limit]
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                if (!m_cv.wait_for(lock, limit, [this] { return m_stop; }))
                {
                    const itimerval off{};
                    setitimer(ITIMER_REAL, &off, nullptr);
                }
            });
        m_mask_restored = pthread_sigmask(SIG_SETMASK, &previous_mask, nullptr) == 0;
    }

    ~PeriodicAlarm()
    {
        if (m_watchdog.joinable())
        {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_stop = true;
            }
            m_cv.notify_one();
            m_watchdog.join();
        }
        if (m_timer_set)
        {
            // Disarm first: a pending tick is handled on return from setitimer, while the counting handler is in place.
            const itimerval off{};
            setitimer(ITIMER_REAL, &off, nullptr);
            setitimer(ITIMER_REAL, &m_previous_timer, nullptr);
        }
        if (m_handler_set)
        {
            sigaction(SIGALRM, &m_previous_action, nullptr);
        }
    }

    bool armed() const
    {
        return m_watchdog.joinable() && m_mask_restored;
    }

private:
    struct sigaction m_previous_action = {};
    itimerval m_previous_timer{};
    bool m_handler_set = false;
    bool m_timer_set = false;
    bool m_mask_restored = false;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_stop = false;
    std::thread m_watchdog;
};

//! Families of the addresses an empty host resolves to, in the order TcpSocket::connect tries them (same hints).
std::vector<int> loopback_families()
{
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_NUMERICSERV;
    addrinfo* head = nullptr;
    REQUIRE(getaddrinfo(nullptr, "1", &hints, &head) == 0);
    std::vector<int> families;
    for (const addrinfo* ai = head; ai != nullptr; ai = ai->ai_next)
    {
        families.push_back(ai->ai_family);
    }
    freeaddrinfo(head);
    return families;
}

//! Connections that fill `listener`'s accept queue (backlog 0), so the kernel drops the SYN of any further connect and
//! that connect stays pending until its timeout.
std::vector<TcpSocket> fill_accept_queue(const TcpSocket& listener, const char* host)
{
    std::vector<TcpSocket> held;
    for (int i = 0; i < 2; ++i)
    {
        try
        {
            held.push_back(TcpSocket::connect(Endpoint{ host, listener.local_port() }, kShort));
        }
        catch (const std::runtime_error&)
        {
            break; // the queue is full
        }
    }
    return held;
}

//! Sends `bytes[0]` at once, then one more byte every `gap` until all are sent, stop() is called or the send fails.
class Trickler
{
public:
    Trickler(TcpSocket& socket, std::vector<uint8_t> bytes, std::chrono::milliseconds gap)
        : m_thread(
              [this, &socket, bytes = std::move(bytes), gap]
              {
                  for (size_t i = 0; i < bytes.size(); ++i)
                  {
                      if (i > 0)
                      {
                          std::unique_lock<std::mutex> lock(m_mutex);
                          if (m_cv.wait_for(lock, gap, [this] { return m_stop; }))
                          {
                              return;
                          }
                      }
                      if (!socket.send_all(&bytes[i], 1))
                      {
                          return;
                      }
                  }
              })
    {
    }

    ~Trickler()
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_cv.notify_one();
        m_thread.join();
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_stop = false;
    std::thread m_thread;
};

} // namespace

TEST_CASE("TcpSocket carries bytes over loopback and reports the peer's state", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    REQUIRE(listener.local_port() != 0);
    REQUIRE_FALSE(listener.accept(kShort).valid());

    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    std::string peer;
    TcpSocket server = listener.accept(kWait, &peer);
    REQUIRE(server.valid());
    REQUIRE(peer.starts_with("127.0.0.1:"));

    const std::array<uint8_t, 4> sent{ 1, 2, 3, 4 };
    std::array<uint8_t, 4> received{};

    SECTION("bytes arrive in order")
    {
        REQUIRE(client.send_all(sent.data(), sent.size()));
        REQUIRE(server.recv_all(received.data(), received.size(), kWait) == RecvResult::Ok);
        REQUIRE(received == sent);
    }
    SECTION("nothing within the timeout")
    {
        REQUIRE(server.recv_all(received.data(), received.size(), kShort) == RecvResult::Timeout);
    }
    SECTION("EOF part-way through a read is closed")
    {
        REQUIRE(client.send_all(sent.data(), 2));
        client.close();
        REQUIRE(server.recv_all(received.data(), received.size(), kWait) == RecvResult::Closed);
    }
}

TEST_CASE("TcpSocket::connect throws when nothing listens", "[transport_tcp][unit]")
{
    uint16_t port = 0;
    {
        TcpSocket probe = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
        port = probe.local_port();
    }
    REQUIRE_THROWS_AS(TcpSocket::connect(Endpoint{ "127.0.0.1", port }, kWait), std::runtime_error);
}

TEST_CASE("TcpSocket::recv_all keeps its timeout when signals interrupt the wait", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    TcpSocket server = listener.accept(kWait);
    REQUIRE(server.valid());

    std::array<uint8_t, 4> received{};
    RecvResult result = RecvResult::Ok;
    std::chrono::steady_clock::duration elapsed{};
    {
        const PeriodicAlarm alarm(std::chrono::milliseconds{ 10 }, std::chrono::milliseconds{ 2000 });
        REQUIRE(alarm.armed());
        const auto start = std::chrono::steady_clock::now();
        result = server.recv_all(received.data(), received.size(), kShort);
        elapsed = std::chrono::steady_clock::now() - start;
    }

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms, "
                    << g_alarm_ticks << " signals");
    CHECK(g_alarm_ticks >= 5);
    CHECK(result == RecvResult::Timeout);
    CHECK(elapsed < std::chrono::milliseconds{ 300 });
}

TEST_CASE("TcpSocket::connect keeps its timeout when signals interrupt the wait", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 0);
    const std::vector<TcpSocket> held = fill_accept_queue(listener, "127.0.0.1");
    REQUIRE_FALSE(held.empty());

    bool threw = false;
    std::chrono::steady_clock::duration elapsed{};
    {
        const PeriodicAlarm alarm(std::chrono::milliseconds{ 10 }, std::chrono::milliseconds{ 2000 });
        REQUIRE(alarm.armed());
        const auto start = std::chrono::steady_clock::now();
        try
        {
            TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kShort);
        }
        catch (const std::runtime_error&)
        {
            threw = true;
        }
        elapsed = std::chrono::steady_clock::now() - start;
    }

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms, "
                    << g_alarm_ticks << " signals");
    CHECK(g_alarm_ticks >= 5);
    CHECK(threw);
    CHECK(elapsed < std::chrono::milliseconds{ 300 });
}

TEST_CASE("TcpSocket::accept keeps its timeout when signals interrupt the wait", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);

    bool valid = true;
    std::chrono::steady_clock::duration elapsed{};
    {
        const PeriodicAlarm alarm(std::chrono::milliseconds{ 10 }, std::chrono::milliseconds{ 2000 });
        REQUIRE(alarm.armed());
        const auto start = std::chrono::steady_clock::now();
        valid = listener.accept(kShort).valid();
        elapsed = std::chrono::steady_clock::now() - start;
    }

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms, "
                    << g_alarm_ticks << " signals");
    CHECK(g_alarm_ticks >= 5);
    CHECK_FALSE(valid);
    CHECK(elapsed < std::chrono::milliseconds{ 300 });
}

TEST_CASE("TcpSocket::send_all gives up on a peer that stops reading within one send timeout", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    TcpSocket server = listener.accept(kWait); // never reads
    REQUIRE(server.valid());

    // More than both socket buffers hold, so the kernel keeps taking partial writes as the receive window grows.
    const std::vector<uint8_t> data(64u * 1024u * 1024u, 0x55);
    bool sent = true;
    std::chrono::steady_clock::duration elapsed{};
    {
        // Ends a send that never gives up (the bug) so the test fails instead of hanging; SIGALRM stays blocked on it.
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        sigset_t alarm;
        sigemptyset(&alarm);
        sigaddset(&alarm, SIGALRM);
        sigset_t previous_mask;
        REQUIRE(pthread_sigmask(SIG_BLOCK, &alarm, &previous_mask) == 0);
        std::thread watchdog(
            [&]
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (!cv.wait_for(lock, std::chrono::seconds{ 15 }, [&] { return done; }))
                {
                    client.shutdown();
                }
            });
        REQUIRE(pthread_sigmask(SIG_SETMASK, &previous_mask, nullptr) == 0);
        {
            const PeriodicAlarm alarm_timer(std::chrono::milliseconds{ 1000 }, std::chrono::milliseconds{ 15000 });
            CHECK(alarm_timer.armed());
            const auto start = std::chrono::steady_clock::now();
            sent = client.send_all(data.data(), data.size());
            elapsed = std::chrono::steady_clock::now() - start;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
        }
        cv.notify_one();
        watchdog.join();
    }

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms, "
                    << g_alarm_ticks << " signals");
    CHECK_FALSE(sent);
    CHECK(elapsed >= core::kMidReadStall - std::chrono::milliseconds{ 100 });
    CHECK(elapsed < core::kMidReadStall + std::chrono::milliseconds{ 1000 });
}

TEST_CASE("TcpSocket::send_all keeps its deadline against a peer that drains a few bytes at a time",
          "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    TcpSocket server = listener.accept(kWait);
    REQUIRE(server.valid());

    // The peer takes 64 bytes every half millisecond (about 128 KB/s) for as long as the send lasts, so 64 MiB cannot
    // get through within the send timeout. The kernel still reports EAGAIN between the bits of room it frees, so this
    // also held before send_all checked its clock after partial progress; it pins the contract for a slow peer.
    std::atomic<bool> stop{ false };
    std::atomic<size_t> drained{ 0 };
    std::thread peer(
        [&]
        {
            // Also the watchdog: a send that never gives up (the bug) is cut off after 15 s, so the test fails
            // instead of draining 64 MiB for minutes.
            const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds{ 15 };
            std::array<uint8_t, 64> buffer{};
            while (!stop.load())
            {
                if (std::chrono::steady_clock::now() >= give_up)
                {
                    client.shutdown();
                    break;
                }
                if (server.recv_all(buffer.data(), buffer.size(), std::chrono::milliseconds{ 1 }) == RecvResult::Ok)
                {
                    drained += buffer.size();
                }
                std::this_thread::sleep_for(std::chrono::microseconds{ 500 });
            }
        });
    const std::vector<uint8_t> data(64u * 1024u * 1024u, 0x55);
    const auto start = std::chrono::steady_clock::now();
    const bool sent = client.send_all(data.data(), data.size());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    stop = true;
    peer.join();

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms, peer drained "
                    << drained.load() << " bytes");
    CHECK(drained.load() > 0);
    CHECK_FALSE(sent);
    CHECK(elapsed >= core::kMidReadStall - std::chrono::milliseconds{ 100 });
    CHECK(elapsed < core::kMidReadStall + std::chrono::milliseconds{ 1000 });
}

TEST_CASE("TcpSocket::send_all keeps its deadline when every sendmsg() makes a little progress", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    TcpSocket server = listener.accept(kWait);
    REQUIRE(server.valid());

    // 64000 bytes at 16 bytes per millisecond take about 4 s, more than the send timeout. The socket buffer holds them
    // all, so sendmsg() never reports EAGAIN: only a deadline checked after partial progress ends the send in time.
    struct Trickle
    {
        Trickle()
        {
            g_trickle = true;
        }
        ~Trickle()
        {
            g_trickle = false;
        }
    } trickle;
    const std::vector<uint8_t> data(64000, 0x55);
    const auto start = std::chrono::steady_clock::now();
    const bool sent = client.send_all(data.data(), data.size());
    const auto elapsed = std::chrono::steady_clock::now() - start;

    INFO("send_all returned " << sent << " after "
                              << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms");
    CHECK_FALSE(sent);
    CHECK(elapsed >= core::kMidReadStall - std::chrono::milliseconds{ 100 });
    CHECK(elapsed < core::kMidReadStall + std::chrono::milliseconds{ 500 });
}

TEST_CASE("TcpSocket::send_all resumes a partial header before the payload", "[transport_tcp][unit]")
{
    auto listener = TcpSocket::listen({ "127.0.0.1", 0 }, 1);
    auto client = TcpSocket::connect({ "127.0.0.1", listener.local_port() }, kWait);
    auto server = listener.accept(kWait);
    REQUIRE(server.valid());
    const std::vector<uint8_t> header(37, 0x12), payload(67, 0x34);
    g_trickle = true;
    const bool sent = client.send_all(header.data(), header.size(), payload.data(), payload.size());
    g_trickle = false;
    REQUIRE(sent);
    std::vector<uint8_t> received(header.size() + payload.size());
    REQUIRE(server.recv_all(received.data(), received.size(), kWait) == RecvResult::Ok);
    auto expected = header;
    expected.insert(expected.end(), payload.begin(), payload.end());
    CHECK(received == expected);
}

TEST_CASE("TcpSocket::recv_all gives a started message one stall window in total", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    TcpSocket server = listener.accept(kWait);
    REQUIRE(server.valid());

    // Every gap is shorter than the stall window; the whole message takes 5 s, longer than it.
    std::array<uint8_t, 6> received{};
    RecvResult result = RecvResult::Ok;
    std::chrono::steady_clock::duration elapsed{};
    {
        const Trickler trickler(client, { 1, 2, 3, 4, 5, 6 }, std::chrono::milliseconds{ 1000 });
        const auto start = std::chrono::steady_clock::now();
        result = server.recv_all(received.data(), received.size(), kWait);
        elapsed = std::chrono::steady_clock::now() - start;
    }

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms");
    CHECK(result == RecvResult::Closed);
    CHECK(elapsed > core::kMidReadStall - std::chrono::milliseconds{ 100 }); // closed by the deadline, not at once
    CHECK(elapsed < core::kMidReadStall + std::chrono::milliseconds{ 500 });
}

TEST_CASE("TcpSocket::recv_until ends at its deadline even when bytes are buffered", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    TcpSocket server = listener.accept(kWait);
    REQUIRE(server.valid());
    const std::array<uint8_t, 4> sent{ 1, 2, 3, 4 };
    REQUIRE(client.send_all(sent.data(), sent.size()));
    std::array<uint8_t, 4> received{};
    // The first byte proves the other three are buffered too.
    REQUIRE(server.recv_all(received.data(), 1, kWait) == RecvResult::Ok);

    // A peer that keeps bytes coming must not stretch the read past its one deadline.
    CHECK(server.recv_until(received.data() + 1, 3, std::chrono::steady_clock::now() - std::chrono::milliseconds{ 1 }) ==
          RecvResult::Closed);
}

TEST_CASE("TcpSocket::connect has one timeout for all resolved addresses", "[transport_tcp][unit]")
{
    // An empty host resolves to the loopback address of each family (::1 and 127.0.0.1); one dual-stack listener with
    // a full accept queue drops the SYN of both.
    const size_t addresses = loopback_families().size();
    if (addresses < 2)
    {
        SKIP("the loopback name resolves to " << addresses << " address(es)");
    }
    std::optional<TcpSocket> listener;
    try
    {
        listener.emplace(TcpSocket::listen(Endpoint{ "::", 0 }, 0));
    }
    catch (const std::runtime_error& e)
    {
        SKIP("no IPv6 loopback: " << e.what());
    }
    // The listener takes IPv4 connections only while IPv6 sockets are dual-stack by default.
    std::ifstream bindv6only("/proc/sys/net/ipv6/bindv6only");
    int v6only = 0;
    if (bindv6only >> v6only && v6only != 0)
    {
        SKIP("net.ipv6.bindv6only=1: an IPv6 listener takes no IPv4 connections");
    }
    const std::vector<TcpSocket> held = fill_accept_queue(*listener, "127.0.0.1");
    REQUIRE_FALSE(held.empty());

    constexpr std::chrono::milliseconds kTimeout{ 1000 };
    const auto start = std::chrono::steady_clock::now();
    REQUIRE_THROWS_AS(TcpSocket::connect(Endpoint{ "", listener->local_port() }, kTimeout), std::runtime_error);
    const auto elapsed = std::chrono::steady_clock::now() - start;

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms for " << addresses
                    << " addresses");
    CHECK(elapsed > kTimeout - std::chrono::milliseconds{ 100 }); // timed out, not refused at once
    CHECK(elapsed < kTimeout + std::chrono::milliseconds{ 300 });
}

TEST_CASE("TcpSocket::connect leaves each later address its share of the timeout", "[transport_tcp][unit]")
{
    // An empty host resolves to the loopback address of each family. The first one hangs (its listener's accept
    // queue is full, so the SYN is dropped) and the second one accepts, on the same port.
    const std::vector<int> families = loopback_families();
    if (families.size() != 2 || families[0] == families[1])
    {
        SKIP("the loopback name does not resolve to one address of each family");
    }
    const auto loopback = [](int family) { return family == AF_INET6 ? "::1" : "127.0.0.1"; };

    std::optional<TcpSocket> hanging;
    std::optional<TcpSocket> accepting;
    for (int attempt = 0; attempt < 20 && !accepting; ++attempt)
    {
        try
        {
            hanging.emplace(TcpSocket::listen(Endpoint{ loopback(families[0]), 0 }, 0));
            accepting.emplace(TcpSocket::listen(Endpoint{ loopback(families[1]), hanging->local_port() }, 4));
        }
        catch (const std::runtime_error& e)
        {
            if (!hanging)
            {
                SKIP("no " << loopback(families[0]) << " loopback: " << e.what());
            }
            hanging.reset(); // the port is taken in the other family: try another one
        }
    }
    REQUIRE(accepting);
    const std::vector<TcpSocket> held = fill_accept_queue(*hanging, loopback(families[0]));
    REQUIRE_FALSE(held.empty());

    constexpr std::chrono::milliseconds kTimeout{ 1000 };
    const auto start = std::chrono::steady_clock::now();
    REQUIRE_NOTHROW(TcpSocket::connect(Endpoint{ "", hanging->local_port() }, kTimeout));
    const auto elapsed = std::chrono::steady_clock::now() - start;

    INFO("connected after " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms");
    // The first address got half of the timeout, not all of it: on a real network the second one needs a round trip.
    CHECK(elapsed > kTimeout / 2 - std::chrono::milliseconds{ 100 });
    CHECK(elapsed < kTimeout / 2 + std::chrono::milliseconds{ 250 });
}

TEST_CASE("TcpSocket::accept reports running out of descriptors as transient", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);

    // Lower the soft descriptor limit to the lowest free descriptor, so accept4 fails with EMFILE.
    const int probe = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    REQUIRE(probe >= 0);
    ::close(probe);
    rlimit previous{};
    REQUIRE(getrlimit(RLIMIT_NOFILE, &previous) == 0);
    rlimit lowered = previous;
    lowered.rlim_cur = static_cast<rlim_t>(probe);
    REQUIRE(setrlimit(RLIMIT_NOFILE, &lowered) == 0);
    std::exception_ptr error;
    try
    {
        listener.accept(kWait);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    REQUIRE(setrlimit(RLIMIT_NOFILE, &previous) == 0);
    // Looked at only now: with no free descriptor, UBSan's vptr check cannot verify the object and reports a false
    // "invalid vptr".
    bool transient = false;
    std::string what;
    try
    {
        if (error)
        {
            std::rethrow_exception(error);
        }
    }
    catch (const core::TransientAcceptError& e)
    {
        transient = true;
        what = e.what();
    }
    catch (const std::exception& e)
    {
        what = e.what();
    }

    INFO(what);
    CHECK(transient);
    // The pending connection was not lost: once descriptors are free again, it is accepted.
    CHECK(listener.accept(kWait).valid());
}

namespace
{

//! A subclass as the remote session link makes one: it reads the descriptor, the base class keeps owning it.
class HandleReader : public core::TcpSocket
{
public:
    HandleReader() = default;
    explicit HandleReader(core::TcpSocket&& socket) : core::TcpSocket(std::move(socket))
    {
    }

    int handle() const
    {
        return native_handle();
    }
};

} // namespace

TEST_CASE("TcpSocket gives a subclass its descriptor and keeps owning it", "[transport_tcp][unit]")
{
    CHECK(HandleReader().handle() == -1);

    core::TcpSocket listener = core::TcpSocket::listen(core::Endpoint{ "127.0.0.1", 0 }, 1);
    HandleReader client(core::TcpSocket::connect(
        core::Endpoint{ "127.0.0.1", listener.local_port() }, std::chrono::milliseconds{ 2000 }));
    const int fd = client.handle();
    REQUIRE(fd >= 0);
    // The socket itself: an option read through the descriptor.
    int type = 0;
    socklen_t length = sizeof(type);
    REQUIRE(getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &length) == 0);
    CHECK(type == SOCK_STREAM);

    HandleReader moved(std::move(client));
    CHECK(client.handle() == -1);
    CHECK(moved.handle() == fd);
    moved.close();
    CHECK(moved.handle() == -1);
}
