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
#include <variant>

namespace plugins::umi
{
namespace
{
namespace fs = std::filesystem;
constexpr auto kDataInterface = "03";
constexpr auto kVendorId = "2e8a";
constexpr auto kProductId = "000a";
constexpr int kPollTimeoutMs = 40;

std::optional<std::string> attribute(const fs::path& path)
{
    std::string value;
    if (!(std::ifstream(path) >> value))
        return std::nullopt;
    return value;
}

struct ProbeError
{
    std::string message;
};

std::variant<std::string, ProbeError> probe_usb(const struct stat& info, const fs::path& sys_dev_char_dir)
{
    if (!S_ISCHR(info.st_mode))
        return ProbeError{ "not a character device" };
    std::error_code ec;
    const auto id = std::to_string(major(info.st_rdev)) + ":" + std::to_string(minor(info.st_rdev));
    const auto iface = fs::canonical(sys_dev_char_dir / id / "device", ec);
    if (ec)
        return ProbeError{ "cannot resolve USB interface in sysfs: " + ec.message() };
    // The data and debug CDC interfaces share a serial.
    const auto interface_number = attribute(iface / "bInterfaceNumber");
    if (!interface_number)
        return ProbeError{ "cannot read USB interface number" };
    if (*interface_number != kDataInterface)
        return ProbeError{ "USB interface " + *interface_number + " is not the UMI data interface (" + kDataInterface +
                           ")" };
    const auto board = iface.parent_path();
    const auto vendor = attribute(board / "idVendor");
    const auto product = attribute(board / "idProduct");
    if (!vendor || !product)
        return ProbeError{ "cannot read USB vendor/product ID" };
    if (*vendor != kVendorId || *product != kProductId)
        return ProbeError{ "USB ID " + *vendor + ":" + *product + " does not match UMI (" + kVendorId + ":" +
                           kProductId + ")" };
    const auto serial = attribute(board / "serial");
    if (!serial)
        return ProbeError{ "cannot read USB serial" };
    return *serial;
}
} // namespace

std::optional<Device> discover(const std::optional<std::string>& port,
                               const std::optional<std::string>& serial,
                               const DiscoveryPaths& paths)
{
    auto identify = [&paths, &port](const std::string& path) -> std::optional<Device>
    {
        struct stat info
        {
        };
        if (::stat(path.c_str(), &info) != 0)
        {
            const int error = errno;
            if (port)
                throw std::system_error(error, std::generic_category(), path + ": cannot inspect UMI port");
            return std::nullopt;
        }
        const auto probe = probe_usb(info, paths.sys_dev_char_dir);
        if (const auto* error = std::get_if<ProbeError>(&probe))
        {
            if (port)
                throw std::invalid_argument(path + ": " + error->message);
            return std::nullopt;
        }
        return Device{ path, std::get<std::string>(probe), paths.sys_dev_char_dir };
    };
    if (port)
    {
        auto device = identify(*port);
        if (device && serial && device->serial != *serial)
            throw std::invalid_argument(*port + ": USB serial " + device->serial + " does not match requested " + *serial);
        return device;
    }
    std::optional<Device> selected;
    for (const auto& entry : fs::directory_iterator(paths.dev_dir))
    {
        if (!entry.path().filename().string().starts_with("ttyACM"))
            continue;
        auto device = identify(entry.path());
        if (!device || (serial && device->serial != *serial))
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
        const auto probe = probe_usb(info, device.sys_dev_char_dir);
        if (const auto* error = std::get_if<ProbeError>(&probe))
            throw std::system_error(ENODEV, std::generic_category(), path_ + ": " + error->message);
        if (std::get<std::string>(probe) != serial_)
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
    const int ready = ::poll(&wait, 1, kPollTimeoutMs);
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
        if (frame.board && *frame.board != serial_)
            throw std::runtime_error(path_ + ": UMI packet board " + *frame.board + " does not match USB serial " +
                                     serial_);
    }
    return frames;
}
} // namespace plugins::umi
