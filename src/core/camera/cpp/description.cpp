// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera/message_socket.hpp"
#include "inc/camera/types.hpp"

#include <algorithm>
#include <cmath>

namespace core::camera
{

namespace
{

// Whether every plane of a pixel stream lies inside its slot. Written with subtractions and a
// division: the numbers may come from another process, and a sum of them could wrap.
bool planes_fit(const StreamDescription& stream)
{
    for (std::uint32_t i = 0; i < stream.plane_count; ++i)
    {
        const PlaneSize size = plane_size_of(stream.pixel_format, stream.width, stream.height, i);
        const std::uint64_t offset = stream.planes[i].offset_bytes;
        const std::uint64_t stride = stream.planes[i].stride_bytes;
        if (size.rows == 0 || size.row_bytes == 0 || stride < size.row_bytes)
        {
            return false;
        }
        // offset + stride * (rows - 1) + row_bytes <= slot_bytes
        if (offset > stream.slot_bytes || size.row_bytes > stream.slot_bytes - offset ||
            size.rows - 1 > (stream.slot_bytes - offset - size.row_bytes) / stride)
        {
            return false;
        }
    }
    return true;
}

// A block of a dmabuf is lower than two to this power.
constexpr std::uint32_t MAX_BLOCK_HEIGHT_LOG2 = 16;

// Whether a pose is one: numbers, and a quaternion of length one.
bool is_a_pose(const Pose& pose)
{
    double length_squared = 0.0;
    for (const double part : pose.orientation)
    {
        length_squared += part * part;
    }
    return std::all_of(pose.position.begin(), pose.position.end(), [](double value) { return std::isfinite(value); }) &&
           std::isfinite(length_squared) && std::abs(length_squared - 1.0) < 1e-3;
}

// Whether a lens model has this many coefficients. OpenCV's takes the first four, five,
// eight, twelve or all fourteen of its list, its fisheye model four; an ideal pinhole has
// none, and neither has a model this build does not know.
bool has_coefficients(DistortionModel model, std::size_t count)
{
    switch (model)
    {
    case DistortionModel::OPENCV:
        return count == 4 || count == 5 || count == 8 || count == 12 || count == 14;
    case DistortionModel::FISHEYE:
        return count == 4;
    case DistortionModel::NONE:
    case DistortionModel::UNKNOWN:
        break;
    }
    return count == 0;
}

// What is wrong with a stream's intrinsics; nothing when they are usable.
std::string problem_with(const Intrinsics& intrinsics)
{
    if (!std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy) || intrinsics.fx <= 0.0 ||
        intrinsics.fy <= 0.0 || !std::isfinite(intrinsics.cx) || !std::isfinite(intrinsics.cy))
    {
        return "needs focal lengths above zero and a principal point, in pixels";
    }
    const bool finite = std::all_of(
        intrinsics.distortion.begin(), intrinsics.distortion.end(), [](double value) { return std::isfinite(value); });
    if (!finite || !has_coefficients(intrinsics.distortion_model, intrinsics.distortion.size()))
    {
        return "needs as many distortion coefficients as its lens model has, all numbers: 4, 5, 8, 12 or 14 for "
               "OpenCV's model, 4 for the fisheye model, none otherwise";
    }
    return {};
}

} // namespace

std::string problem_with(const GroupDescription& group)
{
    if (group.id.empty())
    {
        return "a camera group needs an id";
    }
    const std::string group_name = "camera group '" + group.id + "'";
    if (group.streams.empty() || group.streams.size() > MAX_STREAMS_PER_GROUP)
    {
        return group_name + " needs between 1 and " + std::to_string(MAX_STREAMS_PER_GROUP) + " streams";
    }
    for (std::size_t i = 0; i < group.streams.size(); ++i)
    {
        const StreamDescription& stream = group.streams[i];
        if (stream.id.empty())
        {
            return group_name + " has a stream without an id";
        }
        const std::string name = "camera stream '" + stream.id + "'";
        for (std::size_t other = 0; other < i; ++other)
        {
            if (group.streams[other].id == stream.id)
            {
                return group_name + " has two streams called '" + stream.id + "'";
            }
        }
        if (stream.slot_count == 0 || stream.slot_count > MAX_SLOTS_PER_STREAM)
        {
            return name + " needs between 1 and " + std::to_string(MAX_SLOTS_PER_STREAM) + " slots";
        }
        if (stream.slot_bytes == 0 || stream.slot_bytes > MAX_SLOT_BYTES)
        {
            return name + " needs a slot size between 1 and " + std::to_string(MAX_SLOT_BYTES) + " bytes";
        }
        if (!std::isfinite(stream.frame_rate) || stream.frame_rate < 0.0)
        {
            return name + " needs a frame rate that is a number, 0 when it is not known";
        }
        if (stream.memory == MemoryKind::CUDA && stream.cuda_device == CudaDeviceUuid{})
        {
            return name + " is in CUDA memory and does not say on which device";
        }
        if (stream.width == 0 || stream.height == 0)
        {
            return name + " needs a width and a height";
        }
        if (stream.plane_count > MAX_PLANES_PER_IMAGE || stream.plane_count != plane_count_of(stream.pixel_format))
        {
            return name + " does not describe every plane of its pixel format";
        }
        if (!planes_fit(stream))
        {
            return name + " has a plane whose rows are shorter than its width needs or do not lie inside the slot";
        }
        if (stream.memory == MemoryKind::DMABUF)
        {
            // A reader takes a plane to end where the next one starts.
            for (std::uint32_t plane = 1; plane < stream.plane_count; ++plane)
            {
                if (stream.planes[plane].offset_bytes <= stream.planes[plane - 1].offset_bytes)
                {
                    return name + " is in dmabuf memory and its planes do not follow one another";
                }
            }
            const bool block_heights = std::all_of(stream.block_height_log2.begin(), stream.block_height_log2.end(),
                                                   [](std::uint32_t log2) { return log2 < MAX_BLOCK_HEIGHT_LOG2; });
            if (stream.dmabuf_layout != DmabufLayout::ROWS &&
                (stream.dmabuf_layout != DmabufLayout::BLOCKS || !block_heights))
            {
                return name + " is in dmabuf memory and does not say how its buffers store the image";
            }
        }
        if (stream.intrinsics)
        {
            if (const std::string problem = problem_with(*stream.intrinsics); !problem.empty())
            {
                return name + " " + problem;
            }
        }
        if (stream.pose && !is_a_pose(*stream.pose))
        {
            return name + " needs a pose of numbers, with a quaternion of length one";
        }
    }
    if (group.imu)
    {
        if (!std::isfinite(group.imu->rate) || group.imu->rate <= 0.0)
        {
            return group_name + " needs a rate above zero for its inertial sensor";
        }
        if (group.imu->capacity < 2 || group.imu->capacity > MAX_IMU_SAMPLES)
        {
            return group_name + " needs a ring of between 2 and " + std::to_string(MAX_IMU_SAMPLES) +
                   " samples for its inertial sensor";
        }
        if (group.imu->pose && !is_a_pose(*group.imu->pose))
        {
            return group_name + " needs a pose of numbers for its inertial sensor, with a quaternion of length one";
        }
    }
    // A reader is sent the descriptors of a group's memory in one message.
    std::size_t descriptors = group.imu ? 1 : 0;
    for (const StreamDescription& stream : group.streams)
    {
        descriptors += stream.descriptor_count();
    }
    if (descriptors > MAX_DESCRIPTORS_PER_MESSAGE)
    {
        return group_name + " has " + std::to_string(descriptors) +
               " descriptors for its memory, and a reader is sent no more than " +
               std::to_string(MAX_DESCRIPTORS_PER_MESSAGE) + ": give its streams fewer slots";
    }
    return {};
}

} // namespace core::camera
