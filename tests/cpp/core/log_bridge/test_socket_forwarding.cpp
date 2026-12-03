// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// SocketForwardSink seen from the receiving end, through the out-of-process emitter (local_sinks() reads
// ISAACCAPTURE_LOG_SOCKET once per process). The receiver here only checks framing, the one thing a C++ writer can
// break for every reader: a 4-byte big-endian length, then that many bytes of one JSON object.

#include <catch2/catch_test_macros.hpp>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <poll.h>
#include <regex>
#include <set>
#include <spawn.h>
#include <string>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace
{

struct Connection
{
    int fd = -1;
    std::vector<uint8_t> buffer;
    std::set<int> pids; //!< "process" of every record read on it
    bool done = false; //!< EOF, or a frame that did not parse; nothing more is read from it
    bool corrupt = false; //!< a frame did not parse
};

//! Reads every complete frame in `c.buffer`; false on the first one that is not a well-formed record.
bool drain(Connection& c, size_t& records)
{
    static const std::regex record(R"(^\{"name":"[^"]*","levelno":[0-9]+,"msg":"[^"]*","created":[0-9.]+,)"
                                   R"("process":([0-9]+)\}$)");
    size_t used = 0;
    while (c.buffer.size() - used >= 4)
    {
        const uint8_t* p = c.buffer.data() + used;
        const uint32_t length = (uint32_t{ p[0] } << 24) | (uint32_t{ p[1] } << 16) | (uint32_t{ p[2] } << 8) | p[3];
        if (length == 0 || length > 1024 * 1024)
        {
            return false;
        }
        if (c.buffer.size() - used - 4 < length)
        {
            break;
        }
        const std::string payload(reinterpret_cast<const char*>(p + 4), length);
        std::smatch match;
        if (!std::regex_match(payload, match, record))
        {
            return false;
        }
        c.pids.insert(std::stoi(match[1]));
        ++records;
        used += 4 + length;
    }
    c.buffer.erase(c.buffer.begin(), c.buffer.begin() + static_cast<std::ptrdiff_t>(used));
    return true;
}

} // namespace

TEST_CASE("Processes forked without exec forward on their own connections, every record intact", "[unit]")
{
    constexpr int kChildren = 4;
    constexpr int kCount = 3000;

    const std::string path =
        (std::filesystem::temp_directory_path() / ("log_bridge_fork_" + std::to_string(::getpid()) + ".sock")).string();
    std::filesystem::remove(path);
    const int listener = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    REQUIRE(listener >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    REQUIRE(::bind(listener, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
    REQUIRE(::listen(listener, 64) == 0);

    std::vector<std::string> env_text;
    for (char** e = environ; *e != nullptr; ++e)
    {
        if (std::strncmp(*e, "ISAACCAPTURE_LOG", 16) != 0)
        {
            env_text.emplace_back(*e);
        }
    }
    env_text.push_back("ISAACCAPTURE_LOG_SOCKET=" + path);
    std::vector<char*> envp;
    for (std::string& e : env_text)
    {
        envp.push_back(e.data());
    }
    envp.push_back(nullptr);
    std::string exe = LOG_BRIDGE_TEST_EMITTER;
    std::string command = "fork-spin";
    std::string logger = "isaaccapture.tests.fork_spin";
    std::string children = std::to_string(kChildren);
    std::string count = std::to_string(kCount);
    char* argv[] = { exe.data(), command.data(), logger.data(), children.data(), count.data(), nullptr };
    pid_t emitter = -1;
    REQUIRE(::posix_spawn(&emitter, exe.c_str(), nullptr, nullptr, argv, envp.data()) == 0);

    // Serve until the emitter has exited and every connection reached EOF (or 30 s).
    std::map<int, Connection> connections;
    size_t records = 0;
    int status = -1;
    bool exited = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline)
    {
        std::vector<pollfd> fds{ { listener, POLLIN, 0 } };
        for (const auto& [fd, c] : connections)
        {
            if (!c.done)
            {
                fds.push_back({ fd, POLLIN, 0 });
            }
        }
        if (exited && fds.size() == 1)
        {
            break;
        }
        ::poll(fds.data(), fds.size(), 50);
        if (fds[0].revents & POLLIN)
        {
            const int fd = ::accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
            if (fd >= 0)
            {
                connections[fd].fd = fd;
            }
        }
        for (size_t i = 1; i < fds.size(); ++i)
        {
            if (fds[i].revents == 0)
            {
                continue;
            }
            Connection& c = connections[fds[i].fd];
            uint8_t chunk[65536];
            const ssize_t n = ::read(c.fd, chunk, sizeof(chunk));
            if (n <= 0)
            {
                c.done = true; // EOF: the writer is gone
                continue;
            }
            c.buffer.insert(c.buffer.end(), chunk, chunk + n);
            if (!drain(c, records))
            {
                c.done = true;
                c.corrupt = true;
                ::close(c.fd); // what the Python receiver does with a bad frame
                c.fd = -1;
            }
        }
        if (!exited && ::waitpid(emitter, &status, WNOHANG) == emitter)
        {
            exited = true;
        }
    }
    if (!exited)
    {
        ::kill(emitter, SIGKILL);
        ::waitpid(emitter, &status, 0);
    }
    ::close(listener);
    std::filesystem::remove(path);

    size_t bad_connections = 0;
    size_t shared_connections = 0;
    std::set<int> pids;
    for (auto& [fd, c] : connections)
    {
        bad_connections += c.corrupt ? 1 : 0;
        shared_connections += c.pids.size() > 1 ? 1 : 0;
        pids.insert(c.pids.begin(), c.pids.end());
        if (c.fd >= 0)
        {
            ::close(c.fd);
        }
    }
    const size_t expected = 1 + static_cast<size_t>(kChildren + 1) * kCount;
    INFO("connections=" << connections.size() << " corrupt=" << bad_connections << " shared=" << shared_connections
                        << " pids=" << pids.size() << " records=" << records << "/" << expected);
    CHECK(exited);
    CHECK((WIFEXITED(status) && WEXITSTATUS(status) == 0));
    CHECK(bad_connections == 0);
    CHECK(shared_connections == 0);
    CHECK(pids.size() == static_cast<size_t>(kChildren + 1));
    CHECK(records == expected);
}
