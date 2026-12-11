// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <log_bridge/logger.hpp>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/wait.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
volatile std::sig_atomic_t stopping = 0;
void stop(int signal)
{
    stopping = signal;
}
using Clock = std::chrono::steady_clock;
struct Child
{
    pid_t pid = -1;
    void terminate()
    {
        if (pid <= 0)
            return;
        kill(-pid, SIGTERM);
        const auto end = Clock::now() + std::chrono::seconds(3);
        int status = 0;
        while (Clock::now() < end)
        {
            const auto result = waitpid(pid, &status, WNOHANG);
            if (result == pid || (result < 0 && errno == ECHILD))
            {
                pid = -1;
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        kill(-pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
        {
        }
        pid = -1;
    }
    ~Child()
    {
        terminate();
    }
    void start(const std::string& executable, const std::string& config, bool check, bool continuous = false)
    {
        std::vector<std::string> words{ executable, "--config", config };
        if (check)
            words.push_back("--check-config");
        else
        {
            words.push_back("--segment-output");
            if (continuous)
            {
                words.push_back("--seconds");
                words.push_back("0");
            }
        }
        std::vector<char*> args;
        for (auto& word : words)
            args.push_back(word.data());
        args.push_back(nullptr);
        const auto parent = getpid();
        pid = fork();
        if (pid < 0)
            throw std::runtime_error("Cannot fork sender");
        if (pid == 0)
        {
            // No allocations or logging between fork and exec: the logger may own threads.
            setpgid(0, 0);
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (getppid() != parent)
                _exit(125);
            execv(executable.c_str(), args.data());
            _exit(127);
        }
        setpgid(pid, pid);
    }
    int wait(Clock::time_point deadline)
    {
        while (!stopping && Clock::now() < deadline)
        {
            int status = 0;
            const auto result = waitpid(pid, &status, WNOHANG);
            if (result == pid)
            {
                pid = -1;
                return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            }
            if (result < 0 && errno != EINTR)
                throw std::runtime_error("Cannot wait for sender");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        terminate();
        return stopping ? 128 + stopping : 124;
    }
};
unsigned number(const std::string& value, unsigned low, unsigned high)
{
    std::size_t used = 0;
    const auto result = std::stoul(value, &used);
    if (used != value.size() || result < low || result > high)
        throw std::invalid_argument("Numeric supervisor option is outside its allowed range");
    return static_cast<unsigned>(result);
}
struct Lock
{
    int fd = -1;
    ~Lock()
    {
        if (fd >= 0)
            close(fd);
    }
};
}
int main(int argc, char** argv)
{
    try
    {
        std::string sender, config, lock_file;
        unsigned retries = 5, delay = 1, seconds = 3600;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--help")
            {
                std::cout
                    << "media_bridge_run --sender EXECUTABLE --config FILE [--restart-attempts 5] [--restart-delay 1] [--seconds 3600] [--lock-file FILE]\n"
                       "Retries failures with exponential backoff capped at 30 seconds. Normal exit does not restart unless --seconds 0 requests continuous service.\n"
                       "seconds=0 runs until stopped; otherwise seconds bounds the entire run, including startup and retries. Camera plugins must already be running.\n";
                return 0;
            }
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + arg);
            const std::string value = argv[i];
            if (arg == "--sender")
                sender = value;
            else if (arg == "--config")
                config = value;
            else if (arg == "--lock-file")
                lock_file = value;
            else if (arg == "--restart-attempts")
                retries = number(value, 0, 100);
            else if (arg == "--restart-delay")
                delay = number(value, 1, 30);
            else if (arg == "--seconds")
                seconds = number(value, 0, 86400);
            else
                throw std::invalid_argument("Unknown supervisor option: " + arg);
        }
        if (sender.empty() || config.empty())
            throw std::invalid_argument("Supply --sender and --config");
        sender = std::filesystem::absolute(sender).string();
        config = std::filesystem::absolute(config).string();
        if (access(sender.c_str(), X_OK) || !std::filesystem::is_regular_file(config))
            throw std::invalid_argument("Sender must be executable and config must exist");
        if (lock_file.empty())
            // Alias paths share exclusion, but YAML paths remain relative to the supplied profile.
            lock_file = std::filesystem::canonical(config).string() + ".run.lock";
        Lock lock;
        lock.fd = open(lock_file.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (lock.fd < 0 || flock(lock.fd, LOCK_EX | LOCK_NB))
            throw std::runtime_error("Another supervisor owns this profile, or its lock file is not writable");
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        std::signal(SIGHUP, stop);
        const auto deadline = seconds ? Clock::now() + std::chrono::seconds(seconds) : Clock::time_point::max();
        const auto initial_delay = delay;
        Child child;
        child.start(sender, config, true);
        const auto checked = child.wait(std::min(deadline, Clock::now() + std::chrono::seconds(10)));
        if (checked != 0)
            return checked;
        const auto logger = isaaccapture::Logger::get("isaaccapture.media_bridge.supervisor");
        for (unsigned attempt = 0; !stopping && Clock::now() < deadline; ++attempt)
        {
            const auto started = Clock::now();
            child.start(sender, config, false, seconds == 0);
            logger->info("Sender started pid={} attempt={}", child.pid, attempt + 1);
            const auto status = child.wait(deadline);
            if ((!status && seconds != 0) || stopping || Clock::now() >= deadline)
                return status;
            if (Clock::now() - started >= std::chrono::seconds(60))
            {
                attempt = 0;
                delay = initial_delay;
            }
            if (attempt >= retries || status == 127)
            {
                logger->error("Sender exited status={}; restart budget exhausted", status);
                return status ? status : 1;
            }
            logger->warn("Sender exited status={}; restarting in {} seconds", status, delay);
            const auto retry_at = std::min(deadline, Clock::now() + std::chrono::seconds(delay));
            while (!stopping && Clock::now() < retry_at)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            delay = std::min(30U, delay * 2);
        }
        return stopping ? 128 + stopping : 124;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Media bridge supervisor: " << error.what() << '\n';
        return 1;
    }
}
