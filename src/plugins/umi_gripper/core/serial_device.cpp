// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/umi_gripper/serial_device.hpp"

#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>

#include <array>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace plugins::umi
{
namespace
{
namespace fs = std::filesystem;

std::string attribute(const fs::path& path)
{
    std::string value;
    std::ifstream(path) >> value;
    return value;
}

std::string data_serial(dev_t number, const fs::path& sys_dev_char_dir)
{
    std::error_code ec;
    const auto id = std::to_string(major(number)) + ":" + std::to_string(minor(number));
    const auto iface = fs::canonical(sys_dev_char_dir / id / "device", ec);
    // The two CDC functions share a serial. Interface 03 is data, not the debug console.
    if (ec || attribute(iface / "bInterfaceNumber") != "03")
        return {};
    const auto board = iface.parent_path();
    if (attribute(board / "idVendor") != "2e8a" || attribute(board / "idProduct") != "000a")
        return {};
    return attribute(board / "serial");
}
} // namespace

std::optional<Device> discover(const std::string& port, const std::string& serial, const DiscoveryPaths& paths)
{
    auto identify = [&paths](const std::string& path) -> std::optional<Device>
    {
        struct stat info
        {
        };
        if (::stat(path.c_str(), &info) != 0 || !S_ISCHR(info.st_mode))
            return std::nullopt;
        const auto id = data_serial(info.st_rdev, paths.sys_dev_char_dir);
        if (id.empty())
            return std::nullopt;
        return Device{ path, id, paths.sys_dev_char_dir };
    };
    if (!port.empty())
    {
        auto device = identify(port);
        if (device && !serial.empty() && device->serial != serial)
            throw std::invalid_argument("Port belongs to a different gripper than the requested serial");
        return device;
    }
    std::optional<Device> selected;
    for (const auto& entry : fs::directory_iterator(paths.dev_dir))
    {
        if (!entry.path().filename().string().starts_with("ttyACM"))
            continue;
        auto device = identify(entry.path());
        if (!device || (!serial.empty() && device->serial != serial))
            continue;
        if (selected)
            throw std::invalid_argument("Multiple grippers found; specify --gripper-serial or --port");
        selected = device;
    }
    return selected;
}

void Reader::check(int rc, const char* action) const
{
    if (rc < 0)
    {
        const int error = errno;
        throw std::system_error(error, std::generic_category(), path_ + ": " + action);
    }
}

Reader::Reader(const Device& device)
    : path_(device.path), serial_(device.serial), fd_(::open(path_.c_str(), O_RDONLY | O_NOCTTY | O_NONBLOCK | O_CLOEXEC))
{
    check(fd_, "open UMI data port");
    try
    {
        check(::flock(fd_, LOCK_EX | LOCK_NB), "lock UMI data port");
        struct stat info
        {
        };
        check(::fstat(fd_, &info), "identify UMI data port");
        if (serial_.empty() || data_serial(info.st_rdev, device.sys_dev_char_dir) != serial_)
            throw std::system_error(ENODEV, std::generic_category(), path_ + ": UMI device changed while opening");
        check(::tcgetattr(fd_, &saved_), "read serial settings");
        auto raw = saved_;
        ::cfmakeraw(&raw);
        raw.c_cflag |= CLOCAL | CREAD;
        raw.c_cflag &= ~CRTSCTS;
        check(::cfsetspeed(&raw, B1000000), "set UMI baud rate");
        check(::tcsetattr(fd_, TCSAFLUSH, &raw), "configure UMI data port");
    }
    catch (...)
    {
        ::close(fd_);
        throw;
    }
}

Reader::~Reader()
{
    ::tcsetattr(fd_, TCSANOW, &saved_);
    ::close(fd_);
}

std::vector<Frame> Reader::read_frames()
{
    pollfd wait{ fd_, POLLIN, 0 };
    const int ready = ::poll(&wait, 1, 40);
    if (!ready || (ready < 0 && errno == EINTR))
        return {};
    check(ready, "poll UMI data port");
    std::array<uint8_t, 4096> buf;
    const auto count = ::read(fd_, buf.data(), buf.size());
    if (count < 0 && (errno == EAGAIN || errno == EINTR) && !(wait.revents & (POLLHUP | POLLERR)))
        return {};
    check(static_cast<int>(count), "read UMI data port");
    if (!count)
        throw std::system_error(ENODEV, std::generic_category(), path_ + ": UMI disconnected");
    auto frames = decoder_.feed({ buf.data(), static_cast<size_t>(count) });
    for (const auto& frame : frames)
    {
        // Protocol v0x10 has no board ID.
        if (!frame.board.empty() && frame.board != serial_)
            throw std::runtime_error(path_ + ": UMI packet board " + frame.board + " does not match USB serial " +
                                     serial_);
    }
    return frames;
}
} // namespace plugins::umi
