// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera/imu_ring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>

namespace core::camera
{

namespace
{

// The layout readers map (camera_protocol.fbs): the count of samples written, then the samples.
constexpr std::size_t HEADER_BYTES = 64;

// Other processes read the ring while its owner writes, and nothing locks. So the ring is
// read and written as atomic words, the samples too: a plain copy that meets a write is a
// data race even when its result is thrown away, and on a processor that reorders loads it
// could pass a check against a count that was in fact read before it.
using Word = std::atomic<std::uint64_t>;
static_assert(Word::is_always_lock_free && sizeof(Word) == sizeof(std::uint64_t) &&
              alignof(Word) == alignof(std::uint64_t));
constexpr std::size_t SAMPLE_WORDS = sizeof(ImuSample) / sizeof(std::uint64_t);
static_assert(SAMPLE_WORDS * sizeof(std::uint64_t) == sizeof(ImuSample) && HEADER_BYTES % sizeof(std::uint64_t) == 0);
using PackedSample = std::array<std::uint64_t, SAMPLE_WORDS>;

Word* words_at(std::byte* bytes)
{
    return std::launder(reinterpret_cast<Word*>(bytes));
}

const Word* words_at(const std::byte* bytes)
{
    return std::launder(reinterpret_cast<const Word*>(bytes));
}

std::uint32_t checked(std::uint32_t capacity)
{
    if (capacity < 2 || capacity > MAX_IMU_SAMPLES)
    {
        throw std::invalid_argument("a ring of inertial samples holds between 2 and " +
                                    std::to_string(MAX_IMU_SAMPLES) + ", not " + std::to_string(capacity));
    }
    return capacity;
}

std::uint64_t ring_bytes(std::uint32_t capacity)
{
    return HEADER_BYTES + std::uint64_t{ capacity } * sizeof(ImuSample);
}

// The oldest sample a reader may copy when `written` have been written: the owner is on the
// one before it.
std::uint64_t oldest_readable(std::uint64_t written, std::uint32_t capacity)
{
    return written >= capacity ? written - capacity + 1 : 0;
}

} // namespace

ImuRing::ImuRing(std::uint32_t capacity, const std::string& name)
    : m_memory(1, ring_bytes(checked(capacity)), name), m_bytes(m_memory.slot(0)), m_capacity(capacity)
{
    for (std::size_t offset = 0; offset < m_bytes.size(); offset += sizeof(Word))
    {
        new (m_bytes.data() + offset) Word(0);
    }
}

void ImuRing::write(std::span<const ImuSample> samples)
{
    Word& count = *words_at(m_bytes.data());
    Word* const ring = words_at(m_bytes.data() + HEADER_BYTES);
    std::uint64_t written = count.load(std::memory_order_relaxed);
    for (const ImuSample& sample : samples)
    {
        PackedSample packed;
        std::memcpy(packed.data(), &sample, sizeof(sample));
        Word* const place = ring + (written % m_capacity) * SAMPLE_WORDS;
        // The place holds the oldest sample, which the count before this one gave up. A reader
        // that sees any word of the new sample must also see that count: hence the fence.
        std::atomic_thread_fence(std::memory_order_release);
        for (std::size_t word = 0; word < SAMPLE_WORDS; ++word)
        {
            place[word].store(packed[word], std::memory_order_relaxed);
        }
        // Counted once it is whole: a reader copies only what the count covers.
        count.store(++written, std::memory_order_release);
    }
}

std::uint64_t ImuRing::written() const
{
    return words_at(m_bytes.data())->load(std::memory_order_acquire);
}

ImuRingView::ImuRingView(UniqueFd descriptor, std::uint32_t capacity)
    : m_memory(std::move(descriptor), 1, ring_bytes(checked(capacity))), m_capacity(capacity)
{
}

std::uint64_t ImuRingView::written() const
{
    return words_at(m_memory.slot(0).data())->load(std::memory_order_acquire);
}

std::vector<ImuSample> ImuRingView::read(std::uint64_t begin, std::uint64_t end) const
{
    std::vector<ImuSample> samples;
    const std::uint64_t so_far = written();
    end = std::min(end, so_far);
    begin = std::max(begin, oldest_readable(so_far, m_capacity));
    if (begin >= end)
    {
        return samples;
    }
    samples.resize(end - begin);
    const Word* const ring = words_at(m_memory.slot(0).data() + HEADER_BYTES);
    for (std::uint64_t number = begin; number < end; ++number)
    {
        const Word* const place = ring + (number % m_capacity) * SAMPLE_WORDS;
        PackedSample packed;
        for (std::size_t word = 0; word < SAMPLE_WORDS; ++word)
        {
            packed[word] = place[word].load(std::memory_order_relaxed);
        }
        // Trivially copyable, which is what the copy needs; the cast says so to the compiler.
        std::memcpy(static_cast<void*>(&samples[number - begin]), packed.data(), sizeof(ImuSample));
    }
    // The owner wrote on while this copied. What it reached is dropped: it may be half one
    // sample and half another. The fence makes the count that is read now one from after
    // the copy, whatever order the processor ran the loads in.
    std::atomic_thread_fence(std::memory_order_acquire);
    const std::uint64_t still = oldest_readable(written(), m_capacity);
    if (still > begin)
    {
        samples.erase(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(std::min(still, end) - begin));
    }
    return samples;
}

} // namespace core::camera
