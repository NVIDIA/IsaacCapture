// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "helper_process.hpp"

#include <media_transport/transport.hpp>
#include <sys/socket.h>
#include <sys/wait.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace core::media_transport
{
namespace
{
using Clock = std::chrono::steady_clock;

std::string helper_executable()
{
#ifdef MEDIA_LIVEKIT_RTP_BUILD_PATH
    std::array<char, 4096> executable{};
    const auto count = ::readlink("/proc/self/exe", executable.data(), executable.size());
    if (count > 0 && static_cast<std::size_t>(count) < executable.size())
    {
        auto directory = std::filesystem::path(std::string(executable.data(), count)).parent_path();
        for (unsigned level = 0; level < 3; ++level, directory = directory.parent_path())
        {
            const auto candidate = directory / "libexec/isaaccapture/media_bridge_livekit_rtp";
            if (::access(candidate.c_str(), X_OK) == 0)
                return candidate.string();
        }
    }
    for (const auto* path : { MEDIA_LIVEKIT_RTP_INSTALL_PATH, MEDIA_LIVEKIT_RTP_BUILD_PATH })
        if (::access(path, X_OK) == 0)
            return path;
    throw std::runtime_error("LiveKit RTP helper is missing; rebuild/install the LiveKit receive helper");
#else
    throw std::runtime_error(
        "Automatic LiveKit receive requires Go at build time; install Go and reconfigure the LiveKit backend");
#endif
}

void wait_control(int fd, short events, Clock::time_point deadline)
{
    for (;;)
    {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (remaining <= 0)
            throw std::runtime_error("LiveKit RTP helper startup timed out");
        pollfd event{ fd, events, 0 };
        const auto result = ::poll(&event, 1, static_cast<int>(remaining));
        if (result < 0 && errno == EINTR)
            continue;
        if (result <= 0)
            throw std::runtime_error("LiveKit RTP helper startup timed out");
        if (event.revents & events)
            return;
        throw std::runtime_error("LiveKit RTP helper exited during startup; check its diagnostics");
    }
}
}

RtpHelper::RtpHelper(const Connection& connection, const std::string& executable)
{
    if (!connection.url.starts_with("wss://") || connection.token.empty() || connection.token.size() > 16384)
        throw std::invalid_argument("LiveKit receive needs a wss:// URL and a nonempty token of at most 16384 bytes");
    char directory[] = "/tmp/isaaccapture-rtp-XXXXXX";
    if (!::mkdtemp(directory))
        throw std::runtime_error("Cannot create private LiveKit RTP directory");
    directory_ = directory;
    socket_path_ = directory_ + "/video.sock";
    int pair[2] = { -1, -1 };
    try
    {
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) < 0)
            throw std::runtime_error("Cannot create LiveKit RTP control channel");
        // Keep spawn sources away from fd 3, including when the caller closed standard descriptors.
        for (auto& fd : pair)
        {
            const int moved = ::fcntl(fd, F_DUPFD_CLOEXEC, 10);
            if (moved < 0)
                throw std::runtime_error("Cannot reserve LiveKit RTP control descriptor");
            ::close(fd);
            fd = moved;
        }
        posix_spawn_file_actions_t actions;
        posix_spawnattr_t attributes;
        if (posix_spawn_file_actions_init(&actions) != 0)
            throw std::runtime_error("Cannot initialize LiveKit RTP spawn actions");
        if (posix_spawnattr_init(&attributes) != 0)
        {
            posix_spawn_file_actions_destroy(&actions);
            throw std::runtime_error("Cannot initialize LiveKit RTP spawn attributes");
        }
        sigset_t mask, defaults;
        sigemptyset(&mask);
        sigemptyset(&defaults);
        sigaddset(&defaults, SIGINT);
        sigaddset(&defaults, SIGTERM);
        // run_camera_plugin blocks shutdown signals; the child must receive them normally.
        int error = posix_spawn_file_actions_adddup2(&actions, pair[1], 3);
        error |= posix_spawn_file_actions_addclosefrom_np(&actions, 4);
        error |= posix_spawnattr_setsigmask(&attributes, &mask);
        error |= posix_spawnattr_setsigdefault(&attributes, &defaults);
        error |= posix_spawnattr_setpgroup(&attributes, 0);
        error |= posix_spawnattr_setflags(
            &attributes, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETPGROUP);
        std::array<char*, 8> argv{ const_cast<char*>(executable.c_str()),
                                   const_cast<char*>("--url"),
                                   const_cast<char*>(connection.url.c_str()),
                                   const_cast<char*>("--socket"),
                                   socket_path_.data(),
                                   const_cast<char*>("--control-fd"),
                                   const_cast<char*>("3"),
                                   nullptr };
        pid_t child = -1;
        if (!error)
            error = ::posix_spawn(&child, executable.c_str(), &actions, &attributes, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attributes);
        if (error)
            throw std::runtime_error("Cannot start LiveKit RTP helper (spawn error " + std::to_string(error) + ")");
        pid_ = child;
        ::close(pair[1]);
        pair[1] = -1;
        control_ = pair[0];
        pair[0] = -1;
        const auto deadline = Clock::now() + std::chrono::seconds(15);
        std::string request(4, '\0');
        const auto size = connection.token.size();
        for (unsigned i = 0; i < 4; ++i)
            request[i] = static_cast<char>(size >> (8 * i));
        request += connection.token;
        for (std::size_t sent = 0; sent < request.size();)
        {
            wait_control(control_, POLLOUT, deadline);
            const auto count =
                ::send(control_, request.data() + sent, request.size() - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (count < 0 && (errno == EINTR || errno == EAGAIN))
                continue;
            if (count <= 0)
                throw std::runtime_error("LiveKit RTP helper rejected startup credentials");
            sent += count;
        }
        wait_control(control_, POLLIN, deadline);
        char ready = 0;
        if (::recv(control_, &ready, 1, 0) != 1 || ready != 'R')
            throw std::runtime_error("LiveKit RTP helper failed before room readiness; check its diagnostics");
    }
    catch (...)
    {
        for (const auto fd : pair)
            if (fd >= 0)
                ::close(fd);
        stop();
        throw;
    }
}

RtpHelper::~RtpHelper()
{
    stop();
}

bool RtpHelper::alive()
{
    std::lock_guard lock(mutex_);
    if (pid_ < 0)
        return false;
    int status = 0;
    const auto result = ::waitpid(pid_, &status, WNOHANG);
    if (result == pid_ || (result < 0 && errno == ECHILD))
    {
        pid_ = -1;
        return false;
    }
    return true;
}

void RtpHelper::stop() noexcept
{
    if (control_ >= 0)
    {
        const char quit = 'Q';
        const auto sent = ::send(control_, &quit, 1, MSG_NOSIGNAL | MSG_DONTWAIT);
        static_cast<void>(sent);
        ::close(control_);
        control_ = -1;
    }
    if (alive())
    {
        ::kill(pid_, SIGTERM);
        const auto deadline = Clock::now() + std::chrono::seconds(2);
        while (alive() && Clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (alive())
        {
            ::kill(pid_, SIGKILL);
            while (::waitpid(pid_, nullptr, 0) < 0 && errno == EINTR)
            {
            }
            pid_ = -1;
        }
    }
    if (!socket_path_.empty())
        ::unlink(socket_path_.c_str());
    if (!directory_.empty())
        ::rmdir(directory_.c_str());
}

std::shared_ptr<RtpHelper> acquire_rtp_helper(const Connection& connection, const std::string& executable)
{
    struct Entry
    {
        std::mutex mutex;
        std::shared_ptr<RtpHelper> helper;
    };
    struct Registry
    {
        std::mutex mutex;
        std::map<std::pair<std::string, std::string>, std::weak_ptr<Entry>> helpers;
    };
    static auto registry = std::make_shared<Registry>();
    const auto key = std::make_pair(connection.url, connection.token);
    std::shared_ptr<Entry> entry;
    {
        std::lock_guard lock(registry->mutex);
        std::erase_if(registry->helpers, [](const auto& item) { return item.second.expired(); });
        auto& slot = registry->helpers[key];
        entry = slot.lock();
        if (!entry)
        {
            entry = std::make_shared<Entry>();
            slot = entry;
        }
    }
    // A room's last release and replacement serialize without blocking other rooms.
    std::lock_guard lock(entry->mutex);
    if (!entry->helper || !entry->helper->alive())
        entry->helper = std::make_shared<RtpHelper>(connection, executable.empty() ? helper_executable() : executable);
    auto helper = entry->helper;
    auto* pointer = helper.get();
    return std::shared_ptr<RtpHelper>(pointer,
                                      [entry, helper = std::move(helper)](RtpHelper*) mutable
                                      {
                                          std::lock_guard release_lock(entry->mutex);
                                          if (entry->helper == helper && helper.use_count() == 2)
                                              entry->helper.reset();
                                          helper.reset();
                                      });
}
}
