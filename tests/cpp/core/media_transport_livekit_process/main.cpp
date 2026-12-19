// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <livekit/helper_process.hpp>
#include <media_transport/transport.hpp>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>

#include <array>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace mt = core::media_transport;
using namespace std::chrono_literals;

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void read_all(int fd, void* data, std::size_t bytes)
{
    auto* output = static_cast<char*>(data);
    while (bytes)
    {
        const auto n = ::read(fd, output, bytes);
        require(n > 0, "Control read failed");
        output += n;
        bytes -= n;
    }
}

int fake_helper(const std::string& url, const std::string& path)
{
    require(getpgrp() == getpid(), "Managed helper shares the caller terminal process group");
    sigset_t mask;
    pthread_sigmask(SIG_SETMASK, nullptr, &mask);
    require(!sigismember(&mask, SIGTERM) && !sigismember(&mask, SIGINT), "Child inherited blocked shutdown signals");
    std::array<unsigned char, 4> header{};
    read_all(3, header.data(), header.size());
    const unsigned size = header[0] | unsigned(header[1]) << 8 | unsigned(header[2]) << 16 | unsigned(header[3]) << 24;
    require(size > 0 && size <= 16384, "Invalid token size");
    std::string token(size, '\0');
    read_all(3, token.data(), token.size());
    require(token == "private-test-token", "Credential pipe mismatch");
    if (url == "wss://fail")
        return 2;
    if (url == "wss://timeout")
    {
        std::this_thread::sleep_for(30s);
        return 3;
    }
    const bool stubborn = url == "wss://stubborn";
    if (stubborn)
        std::signal(SIGTERM, SIG_IGN);
    std::thread(
        [stubborn, path]
        {
            char byte;
            const auto received = ::read(3, &byte, 1);
            static_cast<void>(received);
            if (!stubborn)
                _exit(0);
            std::filesystem::create_directory(path + ".stopping");
        })
        .detach();
    const int listener = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    require(path.size() < sizeof(address.sun_path), "Socket path too long");
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    require(bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "Fake bind failed");
    require(listen(listener, 8) == 0, "Fake listen failed");
    require(write(3, "R", 1) == 1, "Readiness write failed");
    for (;;)
    {
        const int client = accept(listener, nullptr, nullptr);
        if (client < 0)
            continue;
        const auto pid = getpid();
        require(::write(client, &pid, sizeof(pid)) == sizeof(pid), "Fake PID write failed");
        ::close(client);
    }
}

pid_t child_pid(const std::shared_ptr<mt::RtpHelper>& helper)
{
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    require(fd >= 0, "Test socket failed");
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, helper->socket_path().c_str(), helper->socket_path().size() + 1);
    require(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "Fake helper unavailable");
    pid_t pid;
    read_all(fd, &pid, sizeof(pid));
    close(fd);
    return pid;
}

int main(int argc, char** argv)
{
    try
    {
        if (argc == 7 && std::string(argv[1]) == "--url")
            return fake_helper(argv[2], argv[4]);
        const auto executable = std::filesystem::canonical("/proc/self/exe").string();
        const mt::Connection connection{ "wss://ready", "private-test-token" };
        sigset_t mask, previous;
        sigemptyset(&mask);
        sigaddset(&mask, SIGTERM);
        sigaddset(&mask, SIGINT);
        pthread_sigmask(SIG_BLOCK, &mask, &previous);
        auto first = mt::acquire_rtp_helper(connection, executable);
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
        auto other = std::async(std::launch::async, [&] { return mt::acquire_rtp_helper(connection, executable); });
        auto second = other.get();
        require(first == second, "Tracks did not share a helper");
        const auto pid = child_pid(first);
        const auto directory = std::filesystem::path(first->socket_path()).parent_path();
        first.reset();
        require(second->alive(), "Releasing one track stopped shared helper");
        ::kill(pid, SIGKILL);
        for (unsigned i = 0; i < 100 && second->alive(); ++i)
            std::this_thread::sleep_for(10ms);
        require(!second->alive(), "Helper crash was not detected");
        auto replacement = mt::acquire_rtp_helper(connection, executable);
        require(replacement != second && replacement->alive(), "Retry did not replace crashed helper");
        second.reset();
        require(!std::filesystem::exists(directory), "Crashed helper directory leaked");
        const auto replacement_pid = child_pid(replacement);
        const auto replacement_dir = std::filesystem::path(replacement->socket_path()).parent_path();
        replacement.reset();
        require(::waitpid(replacement_pid, nullptr, WNOHANG) == -1 && errno == ECHILD, "Child was not reaped");
        require(!std::filesystem::exists(replacement_dir), "Shutdown directory leaked");
        for (const auto* url : { "wss://fail", "wss://timeout" })
        {
            bool rejected = false;
            try
            {
                mt::acquire_rtp_helper({ url, "private-test-token" }, executable);
            }
            catch (const std::runtime_error&)
            {
                rejected = true;
            }
            require(rejected, "Failed startup accepted");
        }
        bool rejected = false;
        try
        {
            mt::acquire_rtp_helper(connection, "/does-not-exist/media_bridge_livekit_rtp");
        }
        catch (const std::runtime_error&)
        {
            rejected = true;
        }
        require(rejected, "Missing helper accepted");
        auto stubborn = mt::acquire_rtp_helper({ "wss://stubborn", "private-test-token" }, executable);
        const auto stubborn_pid = child_pid(stubborn);
        const auto stopping = stubborn->socket_path() + ".stopping";
        const auto start = std::chrono::steady_clock::now();
        auto closing = std::async(std::launch::async, [helper = std::move(stubborn)]() mutable { helper.reset(); });
        while (!std::filesystem::exists(stopping) && std::chrono::steady_clock::now() - start < 1s)
            std::this_thread::sleep_for(1ms);
        require(std::filesystem::exists(stopping), "Helper shutdown did not start");
        std::filesystem::remove(stopping);
        auto independent = std::async(std::launch::async, [&] { return mt::acquire_rtp_helper(connection, executable); });
        require(independent.wait_for(1s) == std::future_status::ready, "Another room's shutdown blocked startup");
        independent.get().reset();
        closing.get();
        require(std::chrono::steady_clock::now() - start < 4s, "Shutdown was not bounded");
        require(::waitpid(stubborn_pid, nullptr, WNOHANG) == -1 && errno == ECHILD, "Stubborn child not reaped");
        std::cout << "Helper sharing, credentials, signal mask, crash recovery and bounded cleanup passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
