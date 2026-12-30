// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_replay_recording/recording.hpp"

#include <camera/options.hpp>
#include <camera/unique_fd.hpp>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace plugins::camera_replay
{

using core::camera::CameraConfig;
using core::camera::OptionReader;
using core::camera::UniqueFd;

MappedFile::MappedFile(const std::string& path)
{
    // Without blocking: a FIFO that nobody writes would hold the open, and the plugin, for good.
    // It is refused below as what is no regular file; for one the flag changes nothing.
    const UniqueFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
    struct stat status = {};
    if (fd.get() < 0 || ::fstat(fd.get(), &status) != 0)
    {
        throw std::system_error(errno, std::generic_category());
    }
    if (!S_ISREG(status.st_mode))
    {
        throw std::system_error(S_ISDIR(status.st_mode) ? EISDIR : EINVAL, std::generic_category());
    }
    if (status.st_size == 0)
    {
        return; // nothing to map: an empty file has no bytes
    }
    void* const mapped = ::mmap(nullptr, static_cast<std::size_t>(status.st_size), PROT_READ, MAP_PRIVATE, fd.get(), 0);
    if (mapped == MAP_FAILED)
    {
        throw std::system_error(errno, std::generic_category());
    }
    m_bytes = static_cast<const std::uint8_t*>(mapped);
    m_size = static_cast<std::size_t>(status.st_size);
}

MappedFile::~MappedFile()
{
    if (m_bytes != nullptr)
    {
        ::munmap(const_cast<std::uint8_t*>(m_bytes), m_size);
    }
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : m_bytes(std::exchange(other.m_bytes, nullptr)), m_size(std::exchange(other.m_size, 0))
{
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept
{
    std::swap(m_bytes, other.m_bytes);
    std::swap(m_size, other.m_size);
    return *this;
}

namespace
{

Recording read_recording(const OptionReader& options, const std::string& name, const std::string& path)
{
    Recording recording;
    recording.name = name;
    recording.path = path;

    std::string extension = std::filesystem::path(path).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
    if (extension == ".h264" || extension == ".264")
    {
        recording.codec = Codec::H264;
    }
    else if (extension == ".h265" || extension == ".hevc" || extension == ".265")
    {
        recording.codec = Codec::HEVC;
    }
    else
    {
        options.fail("recording '" + path +
                     "' is not named as a raw H.264 stream (.h264, .264) or a raw HEVC stream (.h265, .hevc, .265)");
    }

    try
    {
        recording.file = MappedFile(path);
    }
    catch (const std::system_error& error)
    {
        options.fail("recording '" + path + "' cannot be read: " + error.code().message());
    }
    try
    {
        recording.units = split_access_units(recording.file.bytes(), recording.codec);
    }
    catch (const std::invalid_argument& unplayable)
    {
        options.fail("recording '" + path + "' " + unplayable.what());
    }
    return recording;
}

} // namespace

Wanted read_options(const CameraConfig& config)
{
    OptionReader options(config);
    Wanted wanted;
    const std::string file = options.text("file", "");
    const std::string left = options.text("left", "");
    const std::string right = options.text("right", "");
    wanted.fps = options.number("fps", 30, 1, 1000);
    const std::string loop = options.text("loop", "on");
    options.finish();
    if (loop != "on" && loop != "off" && loop != "seamless")
    {
        options.fail("option 'loop' is '" + loop + "'; it takes on, off or seamless");
    }
    wanted.loop = loop == "on" ? Loop::ON : loop == "off" ? Loop::OFF : Loop::SEAMLESS;

    const bool pair = !left.empty() || !right.empty();
    if (pair ? (!file.empty() || left.empty() || right.empty()) : file.empty())
    {
        options.fail("one recording is named with 'file', a pair of recordings with 'left' and 'right'");
    }
    if (!pair)
    {
        wanted.recordings.push_back(read_recording(options, "0", file));
        return wanted;
    }
    wanted.recordings.push_back(read_recording(options, "left", left));
    wanted.recordings.push_back(read_recording(options, "right", right));
    const std::size_t frames = wanted.recordings[0].units.size();
    if (wanted.recordings[1].units.size() != frames)
    {
        // Frames of the same index are one frame set, so a pair has as many in each.
        options.fail("recording '" + left + "' has " + std::to_string(frames) + " frame(s) and '" + right + "' has " +
                     std::to_string(wanted.recordings[1].units.size()) + "; the two of a pair have the same number");
    }
    return wanted;
}

} // namespace plugins::camera_replay
