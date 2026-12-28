// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "calibration.hpp"
#include "camera_source.hpp"
#include "publisher.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace core::camera
{

// Slots per stream unless a camera says otherwise: one for the newest frame set, one for the
// camera to write ahead, and six for readers' windows.
inline constexpr std::uint32_t DEFAULT_SLOT_COUNT = 8;

/**
 * @brief The cameras of one plugin process: gives each its pools and serves them all to
 * readers on one endpoint.
 */
class CameraHost
{
public:
    /**
     * @throws std::system_error if another process serves the endpoint or it cannot be bound.
     */
    explicit CameraHost(const std::string& endpoint_path);

    // Stops the cameras and the endpoint.
    ~CameraHost();

    CameraHost(const CameraHost&) = delete;
    CameraHost& operator=(const CameraHost&) = delete;

    /**
     * @brief Add a camera and allocate its pools: before start(), or while the host serves,
     * when the camera starts at once. A camera that was let go of (release_lost()) is taken
     * back under its id: it goes on in its group, its pools and its sample ring, and readers
     * see a restart. The group's description stays as it was first given.
     * @param slot_count For streams the camera described without one.
     * @param calibration The lens and the pose of streams as a calibration file gives them,
     * which take the place of what the camera says.
     * @throws std::invalid_argument if the camera's description is not usable, the calibration
     * is not for its streams, its id is taken by a camera that runs, or it comes back with
     * other streams or another inertial sensor than it had.
     */
    void add_camera(std::unique_ptr<CameraSource> source,
                    std::uint32_t slot_count = DEFAULT_SLOT_COUNT,
                    const Calibration& calibration = {});

    /**
     * @brief Stop and let go of every camera whose source says its camera is lost, and return
     * their ids. Their groups stay, with what readers hold, and add_camera() takes a camera
     * back. Each group restarts here, so that a reader which comes while its camera is away
     * is not shown what the camera saw before it left. Called from the thread that adds
     * cameras.
     */
    std::vector<std::string> release_lost();

    /**
     * @brief Start serving readers, then the cameras. When a camera cannot start, everything
     * that did is stopped again before its error is passed on, and start() can be retried.
     */
    void start();

    // Stops the cameras, then closes every reader.
    void stop();

    std::size_t camera_count() const;
    std::size_t reader_count() const;

    /**
     * @brief Log what each camera did since the previous call: frame sets published, and as a
     * warning, frame sets it had to drop for lack of a free slot and events a reader did not take.
     */
    void log_activity();

    // For counters and descriptions; publishing goes through each camera's FrameOutput.
    const Publisher& publisher() const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace core::camera
