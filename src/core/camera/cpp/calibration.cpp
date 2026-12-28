// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera/calibration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace core::camera
{

namespace
{

// How far from one the length of an orientation in a file may be and still be meant as a unit
// quaternion: what rounding its parts to two decimals leaves.
constexpr double MAX_ORIENTATION_LENGTH_ERROR = 0.01;

[[noreturn]] void fail(const std::string& path, const YAML::Mark& mark, const std::string& what)
{
    const std::string line = mark.is_null() ? "" : ":" + std::to_string(mark.line + 1);
    throw std::invalid_argument(path + line + ": " + what);
}

// Reads the entries of one map of the file, and refuses the ones nobody asked for.
class Entries
{
public:
    Entries(const std::string& path, const YAML::Node& node, std::string what)
        : m_path(path), m_node(node), m_what(std::move(what))
    {
        if (!node.IsMap())
        {
            fail(path, node.Mark(), m_what + " takes entries of the form `name: value`");
        }
    }

    // The entry of that name; an undefined node when it is not there.
    YAML::Node find(std::string_view name)
    {
        m_read.emplace_back(name);
        return m_node[std::string(name)];
    }

    template <typename Value>
    Value required(std::string_view name, const std::string& form)
    {
        const YAML::Node node = find(name);
        if (!node.IsDefined())
        {
            fail(m_path, m_node.Mark(), m_what + " needs `" + std::string(name) + "`, " + form);
        }
        try
        {
            return node.as<Value>();
        }
        catch (const YAML::Exception&)
        {
            fail(m_path, node.Mark(), "`" + std::string(name) + "` of " + m_what + " takes " + form);
        }
    }

    void finish() const
    {
        for (const auto& entry : m_node)
        {
            const std::string name = entry.first.IsScalar() ? entry.first.Scalar() : "";
            if (std::find(m_read.begin(), m_read.end(), name) == m_read.end())
            {
                fail(m_path, entry.first.Mark(), m_what + " has no entry '" + name + "'");
            }
        }
    }

private:
    const std::string& m_path;
    const YAML::Node m_node;
    std::string m_what;
    std::vector<std::string> m_read;
};

Intrinsics read_intrinsics(const std::string& path, const YAML::Node& node, const std::string& stream)
{
    Entries entries(path, node, "`intrinsics` of stream '" + stream + "'");
    Intrinsics intrinsics;
    intrinsics.fx = entries.required<double>("fx", "a number of pixels");
    intrinsics.fy = entries.required<double>("fy", "a number of pixels");
    intrinsics.cx = entries.required<double>("cx", "a number of pixels");
    intrinsics.cy = entries.required<double>("cy", "a number of pixels");
    if (const YAML::Node model = entries.find("distortion_model"); model.IsDefined())
    {
        const std::string name = model.IsScalar() ? model.Scalar() : "";
        if (name == "opencv")
        {
            intrinsics.distortion_model = DistortionModel::OPENCV;
        }
        else if (name == "fisheye")
        {
            intrinsics.distortion_model = DistortionModel::FISHEYE;
        }
        else if (name != "none")
        {
            fail(path, model.Mark(), "`distortion_model` is `none`, `opencv` or `fisheye`");
        }
    }
    if (entries.find("distortion").IsDefined())
    {
        intrinsics.distortion =
            entries.required<std::vector<double>>("distortion", "a list of numbers, as in `[0.1, -0.2, 0.0, 0.0]`");
    }
    entries.finish();
    if (const std::string problem = problem_with(intrinsics); !problem.empty())
    {
        fail(path, node.Mark(), "`intrinsics` of stream '" + stream + "' " + problem);
    }
    return intrinsics;
}

Pose read_pose(const std::string& path, const YAML::Node& node, const std::string& stream)
{
    Entries entries(path, node, "`pose` of stream '" + stream + "'");
    Pose pose;
    pose.position =
        entries.required<std::array<double, 3>>("position", "three numbers of metres, as in `[0.1, 0.0, 0.0]`");
    pose.orientation =
        entries.required<std::array<double, 4>>("orientation", "a quaternion x y z w, as in `[0.0, 0.0, 0.0, 1.0]`");
    entries.finish();

    // A quaternion written to a few decimals is not of length one to the last digit. One that
    // is close is made so; one that is not is a mistake, as four zeros are.
    double length = 0.0;
    for (const double part : pose.orientation)
    {
        length += part * part;
    }
    length = std::sqrt(length);
    if (!std::isfinite(length) || std::abs(length - 1.0) > MAX_ORIENTATION_LENGTH_ERROR)
    {
        fail(path, node.Mark(),
             "`orientation` of stream '" + stream + "' is not a rotation: a quaternion x y z w has length one");
    }
    for (double& part : pose.orientation)
    {
        part /= length;
    }
    if (!std::all_of(pose.position.begin(), pose.position.end(), [](double value) { return std::isfinite(value); }))
    {
        fail(path, node.Mark(), "`position` of stream '" + stream + "' takes three numbers of metres");
    }
    return pose;
}

StreamCalibration read_stream(const std::string& path, const YAML::Node& node, const std::string& stream)
{
    Entries entries(path, node, "stream '" + stream + "'");
    StreamCalibration calibration;
    if (const YAML::Node intrinsics = entries.find("intrinsics"); intrinsics.IsDefined())
    {
        calibration.intrinsics = read_intrinsics(path, intrinsics, stream);
        calibration.width =
            entries.required<std::uint32_t>("width", "the width in pixels of the image its intrinsics are for");
        calibration.height =
            entries.required<std::uint32_t>("height", "the height in pixels of the image its intrinsics are for");
    }
    if (const YAML::Node pose = entries.find("pose"); pose.IsDefined())
    {
        calibration.pose = read_pose(path, pose, stream);
    }
    entries.finish();
    if (!calibration.intrinsics && !calibration.pose)
    {
        fail(path, node.Mark(), "stream '" + stream + "' needs `intrinsics`, a `pose` or both");
    }
    return calibration;
}

} // namespace

Calibration load_calibration_file(const std::string& path)
{
    YAML::Node root;
    try
    {
        root = YAML::LoadFile(path);
    }
    catch (const YAML::BadFile&)
    {
        throw std::invalid_argument(path + ": the calibration file cannot be read");
    }
    catch (const YAML::ParserException& error)
    {
        fail(path, error.mark, "not valid YAML: " + error.msg);
    }
    if (!root.IsMap())
    {
        fail(path, root.Mark(), "a calibration starts with `streams:`");
    }
    Entries entries(path, root, "a calibration");
    const YAML::Node streams = entries.find("streams");
    if (!streams.IsDefined())
    {
        fail(path, root.Mark(), "a calibration starts with `streams:`");
    }
    entries.finish();
    if (!streams.IsMap() || streams.size() == 0)
    {
        fail(path, streams.Mark(), "`streams:` lists streams by name, each with `intrinsics`, a `pose` or both");
    }

    Calibration calibration;
    for (const auto& stream : streams)
    {
        if (!stream.first.IsScalar() || stream.first.Scalar().empty())
        {
            fail(path, stream.first.Mark(), "a stream needs a name");
        }
        calibration[stream.first.Scalar()] = read_stream(path, stream.second, stream.first.Scalar());
    }
    return calibration;
}

void apply_calibration(const Calibration& calibration, GroupDescription& group)
{
    for (const auto& [name, measured] : calibration)
    {
        const auto stream =
            std::find_if(group.streams.begin(), group.streams.end(),
                         [&](const StreamDescription& candidate) { return candidate.id == group.id + "/" + name; });
        if (stream == group.streams.end())
        {
            std::string streams;
            for (const StreamDescription& candidate : group.streams)
            {
                streams += (streams.empty() ? "" : ", ") + candidate.id;
            }
            throw std::invalid_argument("camera '" + group.id + "': its calibration names a stream '" + name +
                                        "', which would be '" + group.id + "/" + name + "'; the camera publishes " +
                                        streams);
        }
        if (measured.intrinsics)
        {
            if (measured.width != stream->width || measured.height != stream->height)
            {
                throw std::invalid_argument("camera '" + group.id + "': the intrinsics of stream '" + name +
                                            "' are for an image of " + std::to_string(measured.width) + "x" +
                                            std::to_string(measured.height) + ", and the camera publishes " +
                                            std::to_string(stream->width) + "x" + std::to_string(stream->height));
            }
            stream->intrinsics = measured.intrinsics;
        }
        if (measured.pose)
        {
            stream->pose = measured.pose;
        }
    }
}

} // namespace core::camera
