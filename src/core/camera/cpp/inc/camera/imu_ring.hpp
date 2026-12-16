// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "host_pool.hpp"
#include "types.hpp"
#include "unique_fd.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace core::camera
{

/**
 * @brief The newest samples of one inertial sensor, in shared host memory.
 *
 * The process that creates the ring writes the samples, each over the oldest. Any process that
 * is sent the ring's descriptor maps it for reading, as it maps a host pool, and copies samples
 * out of it whenever it likes: nothing waits for a reader, and a reader waits for nobody.
 * Samples are counted from the first one written, and a sample keeps its number.
 */
class ImuRing
{
public:
    /**
     * @param capacity Samples the ring has room for. One of them is being written at any
     * moment, so a reader finds the newest `capacity - 1`.
     * @throws std::invalid_argument for a capacity below 2 or above MAX_IMU_SAMPLES.
     * @throws std::system_error if the memory cannot be allocated or sealed.
     */
    ImuRing(std::uint32_t capacity, const std::string& name);

    std::uint32_t capacity() const
    {
        return m_capacity;
    }

    // The ring's descriptor, to send to another process. The ring keeps owning it.
    int descriptor() const
    {
        return m_memory.descriptor();
    }

    // Adds samples, the oldest first. From one thread at a time.
    void write(std::span<const ImuSample> samples);

    // The samples written so far, which is the number the next one gets.
    std::uint64_t written() const;

private:
    HostPool m_memory;
    std::span<std::byte> m_bytes; // the ring: its count, then its samples
    std::uint32_t m_capacity = 0;
};

/**
 * @brief Another process's read-only mapping of an ImuRing, made from the descriptor it was sent.
 */
class ImuRingView
{
public:
    /**
     * @param descriptor Of the ring. It is closed once the ring is mapped.
     * @param capacity As the ring was created with.
     * @throws std::system_error if the descriptor cannot be mapped.
     * @throws std::invalid_argument for a capacity a ring cannot have, or a descriptor that
     * holds less than the ring needs.
     */
    ImuRingView(UniqueFd descriptor, std::uint32_t capacity);

    // The samples written so far.
    std::uint64_t written() const;

    /**
     * @brief Copies the samples numbered `begin` up to, not including, `end`, the oldest
     * first. Fewer come back when `end` is ahead of what was written, and when the oldest of
     * them were overwritten: the ones returned are then the newest of the range. Safe from
     * any thread, while the owner writes.
     */
    std::vector<ImuSample> read(std::uint64_t begin, std::uint64_t end) const;

private:
    HostPoolView m_memory;
    std::uint32_t m_capacity = 0;
};

} // namespace core::camera
