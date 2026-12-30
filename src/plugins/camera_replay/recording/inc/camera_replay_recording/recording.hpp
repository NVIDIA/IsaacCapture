// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "annexb.hpp"

#include <camera/camera_source.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace plugins::camera_replay
{

// A file mapped read-only: its bytes are the kernel's pages, not a copy of the process's.
class MappedFile
{
public:
    MappedFile() = default;

    // @throws std::system_error when the file cannot be opened or mapped.
    explicit MappedFile(const std::string& path);
    ~MappedFile();
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    std::span<const std::uint8_t> bytes() const
    {
        return { m_bytes, m_size };
    }

private:
    const std::uint8_t* m_bytes = nullptr;
    std::size_t m_size = 0;
};

// One file of a camera and where its frames are: one stream of the camera.
struct Recording
{
    std::string name; // what follows the camera's id in the stream's id
    std::string path;
    Codec codec = Codec::H264;
    MappedFile file;
    std::vector<AccessUnit> units; // one per frame
};

// What happens after a recording's last frame.
enum class Loop
{
    ON, // it starts again, and readers are told the camera restarted
    OFF, // the camera ends
    SEAMLESS, // it starts again as if the first frame followed the last
};

// What a camera's options ask for, with its recordings read.
struct Wanted
{
    std::vector<Recording> recordings; // one, or the left and the right of a pair
    std::uint32_t fps = 30;
    Loop loop = Loop::ON;
};

/**
 * @brief Reads a camera's options and its recordings: `file`, or `left` and `right`; `fps`;
 * `loop` (on, off or seamless). No decoder is needed for it.
 * @throws std::invalid_argument for an option the backend does not accept, and, naming the
 * file, for a recording the plugin does not play.
 */
Wanted read_options(const core::camera::CameraConfig& config);

} // namespace plugins::camera_replay
