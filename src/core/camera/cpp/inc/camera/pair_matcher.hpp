// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace core::camera
{

/**
 * @brief Puts the images of two sensors that are triggered together into pairs, by the
 * moment each sensor began its frame. For a camera whose SDK hands over each sensor's images
 * on their own, such as a stereo pair behind two capture sessions.
 *
 * One image of each sensor waits for its partner. A newer image of the same sensor takes
 * its place, and of two images that are not of one moment the older has missed its partner:
 * what add() drops is the caller's to give back to the SDK. So at most one image of a
 * sensor waits, and a pair is found as long as a sensor's image is handed over before the
 * other sensor's next one.
 *
 * Not safe for two threads at once: a camera that reads its sensors on two threads holds a
 * lock of its own around add(), and around publishing the pair if frame sets are to go out
 * in order.
 */
template <typename Image>
class PairMatcher
{
public:
    /** @brief What became of an image that was added, and of the one that waited. */
    struct Result
    {
        /// The two images of one moment, by sensor; nothing while one still waits.
        std::optional<std::array<Image, 2>> pair;
        /// How much later sensor 1 began its frame than sensor 0, for a pair.
        std::int64_t apart_ns = 0;
        /// The images that will find no partner, by sensor.
        std::array<std::optional<Image>, 2> dropped;
    };

    /** @param tolerance_ns Images that began no further apart than this are of one moment. */
    explicit PairMatcher(std::uint64_t tolerance_ns) : m_tolerance_ns(static_cast<std::int64_t>(tolerance_ns))
    {
    }

    /** @brief Takes the image of `sensor` (0 or 1) that began its frame at `start_ns`. */
    Result add(std::size_t sensor, Image image, std::uint64_t start_ns)
    {
        // Only one sensor's image waits between two calls, so an image is dropped here either
        // because a newer one of its sensor came or because it is the older of a mismatch.
        Result result;
        std::optional<Waiting>& mine = m_waiting.at(sensor);
        std::optional<Waiting>& other = m_waiting.at(1 - sensor);
        if (mine)
        {
            result.dropped[sensor] = std::move(mine->image);
        }
        mine = Waiting{ std::move(image), static_cast<std::int64_t>(start_ns) };
        if (!other)
        {
            return result;
        }
        const std::int64_t apart = m_waiting[1]->start_ns - m_waiting[0]->start_ns;
        if (apart >= -m_tolerance_ns && apart <= m_tolerance_ns)
        {
            result.pair = std::array<Image, 2>{ std::move(m_waiting[0]->image), std::move(m_waiting[1]->image) };
            result.apart_ns = apart;
            m_waiting = {};
            return result;
        }
        // The older of the two has missed its partner; the newer one waits on.
        const std::size_t older = apart > 0 ? 0 : 1;
        result.dropped[older] = std::move(m_waiting[older]->image);
        m_waiting[older].reset();
        return result;
    }

    /** @brief Forgets the images that wait and returns them, by sensor: the camera stops. */
    std::array<std::optional<Image>, 2> clear()
    {
        std::array<std::optional<Image>, 2> waited;
        for (std::size_t sensor = 0; sensor < waited.size(); ++sensor)
        {
            if (m_waiting[sensor])
            {
                waited[sensor] = std::move(m_waiting[sensor]->image);
                m_waiting[sensor].reset();
            }
        }
        return waited;
    }

private:
    struct Waiting
    {
        Image image;
        std::int64_t start_ns = 0;
    };

    std::array<std::optional<Waiting>, 2> m_waiting;
    std::int64_t m_tolerance_ns;
};

} // namespace core::camera
