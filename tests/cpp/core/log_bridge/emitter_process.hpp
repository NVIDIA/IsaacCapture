// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Starts log_bridge_test_emitter as its own process: local_sinks() reads the environment once per process, so each
// logging setup a test needs is a fresh emitter.

#include <sys/types.h>
#include <sys/wait.h>

#include <csignal>
#include <spawn.h>
#include <string>
#include <string_view>
#include <unistd.h> // environ (glibc declares it under _GNU_SOURCE, which g++ defines)
#include <vector>

namespace log_bridge_test
{

//! Runs the emitter with `args`, in this process's environment without any ISAACCAPTURE_LOG* variable plus `env`
//! ("NAME=value" entries). The pid, or -1 when it could not be started.
inline pid_t spawn_emitter(const std::vector<std::string>& env, const std::vector<std::string>& args)
{
    std::vector<std::string> env_text;
    for (char** e = environ; *e != nullptr; ++e)
    {
        constexpr std::string_view kLogVariables = "ISAACCAPTURE_LOG";
        if (std::string_view(*e).substr(0, kLogVariables.size()) != kLogVariables)
        {
            env_text.emplace_back(*e);
        }
    }
    env_text.insert(env_text.end(), env.begin(), env.end());
    std::vector<char*> envp;
    for (std::string& e : env_text)
    {
        envp.push_back(e.data());
    }
    envp.push_back(nullptr);

    std::vector<std::string> arg_text{ LOG_BRIDGE_TEST_EMITTER };
    arg_text.insert(arg_text.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& a : arg_text)
    {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);

    pid_t pid = -1;
    return ::posix_spawn(&pid, arg_text[0].c_str(), nullptr, nullptr, argv.data(), envp.data()) == 0 ? pid : -1;
}

//! Ends an emitter that did not exit in time and reaps it into `status`.
inline void kill_and_reap(pid_t pid, int& status)
{
    ::kill(pid, SIGKILL);
    ::waitpid(pid, &status, 0);
}

} // namespace log_bridge_test
