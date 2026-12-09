// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The camera input over the camera interface's CameraReader: one stereo pair of one camera group, in host memory or
// copied there from a GPU.
#pragma once

#include <pose_camera_input/camera_input.hpp>

#include <memory>
#include <string>
#include <string_view>

namespace pose_provider
{

/** @brief The camera group to read, which of its streams are the left and right eyes, and which plugin serves it. */
struct CameraSource
{
    std::string group;
    std::string left_stream;
    std::string right_stream;
    std::string instance; //!< The camera plugin's instance name; with no endpoint either, every plugin is asked.
    std::string endpoint; //!< The camera plugin's socket path, instead of an instance.
};

/**
 * @brief Parses GROUP[:OPTION,...], the options left=STREAM, right=STREAM and instance=NAME or endpoint=PATH in any
 * order. The eyes default to GROUP/left and GROUP/right.
 * @throws std::invalid_argument saying what is wrong, including an instance name the camera interface refuses.
 */
CameraSource parse_camera_source(std::string_view text);

/**
 * @brief An input that subscribes to the source parse_camera_source() reads from @p camera_source, in order with a
 * window of one frame set. It keeps trying to subscribe on a thread of its own until it is subscribed, and hands out
 * the description with the group's first frame set. It copies an eye's image on a GPU into host memory of its own,
 * and with both eyes copied gives the frame set back before handing out the frame; until the frame is released, it
 * takes no further frame set. Its destruction waits for that thread's CameraReader::open() in progress: up to the
 * handshake timeout for each answer it waits for, the listing and the subscription of a named plugin, and while it
 * looks through every camera plugin of this user, up to the probe timeout for each that does not answer.
 * @throws std::invalid_argument for a malformed @p camera_source; std::system_error if its descriptors cannot be made.
 */
std::unique_ptr<ICameraInput> make_camera_reader_input(const std::string& camera_source);

} // namespace pose_provider
