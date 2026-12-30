// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anatomical.hpp"

#include "hand_points.hpp"
#include "inc/revohuman_plugin/sdk.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace plugins::revohuman
{
namespace
{
using namespace hand_math;

constexpr M kWristAxes{ 0, -1, 0, -1, 0, 0, 0, 0, -1 };
constexpr V kDorsal{ -1, 0, 0 };
constexpr std::array<std::array<SdkPoint, 3>, 4> kLinks{ {
    { kIndexMcp, kIndexPip, kIndexDip },
    { kMiddleMcp, kMiddlePip, kMiddleDip },
    { kRingMcp, kRingPip, kRingDip },
    { kLittleMcp, kLittlePip, kLittleDip },
} };

// A new keypoint set may reorder points or change their rules: review the thumb dorsal directions and the wrist.
static_assert(RH_HAND_KEYPOINT_COUNT == 22 && RH_HAND_KEYPOINTS_VERSION == 1);

// The constants fitted from recordings (anatomical_calibration.inc); the SDK gives the rest at q*.
struct AnatomicalFingerFit
{
    V root, direction, lengths;
};
struct AnatomicalThumbFit
{
    V cmc, mcp_in_pip, ip_in_dip, tip_in_dip;
    double metacarpal_length;
};
struct AnatomicalFit
{
    std::array<double, kGloveJointCount> flat_angles;
    std::array<AnatomicalFingerFit, 4> fingers;
    AnatomicalThumbFit thumb;
    double plane_x;
    std::array<AnatomicalTaxelBind, 14> taxel_bind;
};

#include "anatomical_calibration.inc"

// The SDK hand model of the recordings the calibration was fitted on (PTV1). P1 shares its link rotations in
// palm_link, so both products complete the calibration with this model's geometry.
constexpr RhHandModel kCalibratedSdkModel = RH_HAND_MODEL_DV1;
// rh_hand_keypoints order: wrist, thumb CMC / MCP / IP / TIP, index to little MCP / PIP / DIP / TIP, palm centre.
constexpr std::size_t kKeyWrist = 0;
constexpr std::size_t kKeyThumbCmc = 1;
constexpr std::size_t kKeyThumbMcp = 2;
// The flat thumb the dorsal directions are taken on: the metacarpal along the SDK CMC to MCP keypoints, the
// proximal and distal phalanges flexed this far toward the palm (a fixed shape, not fitted).
constexpr double kThumbMcpFlexion = 10 * std::numbers::pi / 180;
constexpr double kThumbIpFlexion = 5 * std::numbers::pi / 180;

M rotation(const RhLinkPose& pose)
{
    M out;
    std::copy_n(pose.r, out.size(), out.begin());
    return out;
}

V position(const double (&p)[3])
{
    return { p[0], p[1], p[2] };
}

// Writes OpenXR joints given in palm_link into the WRIST frame of the output; NaN quantities stay invalid.
class Output
{
public:
    Output(HandJointPoses& out, const V& wrist) : out_(out), wrist_(wrist)
    {
    }
    void operator()(std::size_t joint, const V& at, const M& axes) const
    {
        const V p = mv(to_wrist_, sub(at, wrist_));
        const auto q = quaternion(mul(to_wrist_, axes));
        if (finite(p))
        {
            out_.joints[joint].mutable_position() = core::Point(p[0], p[1], p[2]);
            out_.position_valid_mask |= 1u << joint;
        }
        if (finite(q))
        {
            out_.joints[joint].mutable_orientation() = core::Quaternion(q[0], q[1], q[2], q[3]);
            out_.orientation_valid_mask |= 1u << joint;
        }
    }

private:
    HandJointPoses& out_;
    V wrist_;
    M to_wrist_ = transpose(kWristAxes);
};

HandJointPoses no_joints()
{
    HandJointPoses out;
    out.joints.fill(core::Pose(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1)));
    out.radii = kAnatomicalRadii;
    return out;
}

// The SDK link rotations in palm_link, NaN where the SDK marks them invalid; false without a valid palm_link.
bool palm_rotations(Hand hand, const RhHandPoints& sdk, std::array<M, kGloveJointCount>& r)
{
    if (sdk.struct_size != sizeof(RhHandPoints) || sdk.points_version != RH_HAND_POINTS_VERSION ||
        sdk.hand != (hand == Hand::Left ? RH_HAND_LEFT : RH_HAND_RIGHT) ||
        (sdk.model != RH_HAND_MODEL_DV1 && sdk.model != RH_HAND_MODEL_P))
        throw std::runtime_error("anatomical requires the PTV1 or P1 SDK hand point set");
    const M to_palm = transpose(rotation(sdk.points[kPalmLink]));
    if (!(sdk.position_valid_mask & sdk.orientation_valid_mask & (1u << kPalmLink)) || !finite(to_palm))
        return false;
    for (std::size_t i = 0; i < r.size(); ++i)
    {
        r[i] = mul(to_palm, rotation(sdk.points[i]));
        if (!(sdk.orientation_valid_mask & (1u << i)))
            r[i].fill(std::numeric_limits<double>::quiet_NaN());
    }
    return true;
}

// WRIST, PALM, the four metacarpals and the four fingers: fixed MCP roots, constant bone lengths, each bone turned
// by the exo link riding it relative to q*.
void put_palm_and_fingers(const std::array<AnatomicalFinger, 4>& fingers,
                          const V& wrist,
                          double plane_x,
                          const std::array<M, kGloveJointCount>& r,
                          const Output& put)
{
    put(core::HandJoint_WRIST, wrist, kWristAxes);
    const V wrist_plane{ plane_x, wrist[1], wrist[2] };
    for (std::size_t finger = 0; finger < fingers.size(); ++finger)
    {
        const auto& fit = fingers[finger];
        const std::size_t proximal = core::HandJoint_INDEX_PROXIMAL + 5 * finger;
        const V base = sub(fit.root, scale(unit(sub(fit.root, wrist_plane)), kAnatomicalMetacarpalLengths[finger]));
        put(proximal - 1, base, frame(sub(base, fit.root), kDorsal));
        if (finger == 1)
            put(core::HandJoint_PALM, scale(add(base, fit.root), .5), kWristAxes);
        V at = fit.root;
        for (std::size_t bone = 0; bone < 3; ++bone)
        {
            const M relative = mul(r[kLinks[finger][bone]], transpose(fit.flat_rotations[bone]));
            const V direction = mv(relative, fit.direction);
            const M axes = frame(scale(direction, -1), mv(relative, kDorsal));
            put(proximal + bone, at, axes);
            at = add(at, scale(direction, fit.lengths[bone]));
            if (bone == 2)
                put(proximal + 3, at, axes);
        }
    }
}

// Thumb dorsal (nail) directions of the metacarpal, proximal and distal phalanges at q*: the nail of the SDK DIP
// link, orthogonal to each bone of the flat thumb.
std::array<V, 3> thumb_dorsal(const V& cmc, const V& mcp, const M& dip)
{
    const V d1 = unit(sub(mcp, cmc));
    V nail = mv(dip, kDorsal);
    nail = unit(sub(nail, scale(d1, dot(nail, d1))));
    V axis = unit(cross(d1, nail));
    const auto flexed = [&](const V& d, double angle)
    {
        return unit(add(add(scale(d, std::cos(angle)), scale(cross(axis, d), std::sin(angle))),
                        scale(axis, dot(axis, d) * (1 - std::cos(angle)))));
    };
    if (dot(sub(flexed(d1, kThumbMcpFlexion), d1), nail) > 0) // positive flexion turns toward the palm
        axis = scale(axis, -1);
    const V d2 = flexed(d1, kThumbMcpFlexion);
    const V d3 = flexed(d2, kThumbIpFlexion);
    std::array<V, 3> out;
    const std::array<V, 3> bones{ d1, d2, d3 };
    for (std::size_t bone = 0; bone < bones.size(); ++bone)
        out[bone] = unit(sub(nail, scale(bones[bone], dot(nail, bones[bone]))));
    return out;
}

// The calibration of one hand: the fitted constants plus the calibrated SDK hand model at q*, in palm_link.
AnatomicalCalibration complete(Hand hand, const AnatomicalFit& fit)
{
    RhHandModelInfo info = RH_STRUCT_INIT(RhHandModelInfo);
    if (rh_hand_model_info(kCalibratedSdkModel, &info) != RH_OK)
        throw std::runtime_error("the C SDK cannot describe the PTV1 hand model: " + sdk_error());
    const std::string sha = sdk_text(info.urdf_sha256);
    if (sha != kCalibratedSdkModelHash)
        throw std::runtime_error("the anatomical calibration was fitted on PTV1 hand model URDF SHA-256 " +
                                 std::string(kCalibratedSdkModelHash) + ", the C SDK gives " + sha +
                                 "; use the C SDK release the plugin pins");
    constexpr std::uint32_t kAllJoints = (1u << kGloveJointCount) - 1u;
    RhHandPoints points = RH_STRUCT_INIT(RhHandPoints);
    RhHandKeypoints keypoints = RH_STRUCT_INIT(RhHandKeypoints);
    if (rh_hand_points(kCalibratedSdkModel, to_rh(hand), fit.flat_angles.data(), kAllJoints, &points) != RH_OK)
        throw std::runtime_error("the C SDK cannot compute the hand points: " + sdk_error());
    if (rh_hand_keypoints(kCalibratedSdkModel, to_rh(hand), fit.flat_angles.data(), kAllJoints, &keypoints) != RH_OK)
        throw std::runtime_error("the C SDK cannot compute the hand keypoints: " + sdk_error());
    if ((points.position_valid_mask & points.orientation_valid_mask) != (1u << RH_HAND_POINT_COUNT) - 1u ||
        keypoints.keypoints_version != RH_HAND_KEYPOINTS_VERSION ||
        keypoints.valid_mask != (1u << RH_HAND_KEYPOINT_COUNT) - 1u)
        throw std::runtime_error("the C SDK gives no complete PTV1 hand at the flat calibration pose");
    const RhLinkPose& palm = points.points[kPalmLink];
    const M to_palm = transpose(rotation(palm));
    const auto in_palm = [&](const double(&at)[3]) { return mv(to_palm, sub(position(at), position(palm.p))); };
    const auto p = [&](SdkPoint link) { return in_palm(points.points[link].p); };
    const auto r = [&](SdkPoint link) { return mul(to_palm, rotation(points.points[link])); };

    AnatomicalCalibration out{};
    out.flat_angles = fit.flat_angles;
    for (std::size_t finger = 0; finger < out.fingers.size(); ++finger)
    {
        const auto& f = fit.fingers[finger];
        const auto& links = kLinks[finger];
        out.fingers[finger] = { f.root, f.direction, f.lengths, { r(links[0]), r(links[1]), r(links[2]) } };
    }
    auto& t = out.thumb;
    t.cmc = fit.thumb.cmc;
    t.mcp_in_pip = fit.thumb.mcp_in_pip;
    t.ip_in_dip = fit.thumb.ip_in_dip;
    t.tip_in_dip = fit.thumb.tip_in_dip;
    t.metacarpal_length = fit.thumb.metacarpal_length;
    t.cmp_origin = p(kThumbCmp);
    constexpr std::array<SdkPoint, 5> kChain{ kThumbCmp, kThumbCmr, kThumbMcp, kThumbPip, kThumbDip };
    for (std::size_t i = 0; i < t.chain_offsets.size(); ++i)
        t.chain_offsets[i] = mv(transpose(r(kChain[i])), sub(p(kChain[i + 1]), p(kChain[i])));
    t.flat_rotations = { r(kThumbCmr), r(kThumbPip), r(kThumbDip) };
    t.dorsal =
        thumb_dorsal(in_palm(keypoints.points[kKeyThumbCmc]), in_palm(keypoints.points[kKeyThumbMcp]), r(kThumbDip));
    out.wrist = in_palm(keypoints.points[kKeyWrist]);
    out.plane_x = fit.plane_x;
    out.taxel_bind = fit.taxel_bind;
    return out;
}

} // namespace

bool anatomical_supports_model_hash(std::string_view sha)
{
    return std::find(kSupportedSdkModelHashes.begin(), kSupportedSdkModelHashes.end(), sha) !=
           kSupportedSdkModelHashes.end();
}

const AnatomicalCalibration& anatomical_calibration(Hand hand)
{
    if (hand == Hand::Left)
    {
        static const AnatomicalCalibration left = complete(Hand::Left, kAnatomicalLeft);
        return left;
    }
    static const AnatomicalCalibration right = complete(Hand::Right, kAnatomicalRight);
    return right;
}

HandJointPoses anatomical_hand_points(Hand hand, const RhHandPoints& sdk)
{
    HandJointPoses out = no_joints();
    std::array<M, kGloveJointCount> r;
    if (!palm_rotations(hand, sdk, r))
        return out;
    const auto& model = anatomical_calibration(hand);
    const Output put(out, model.wrist);
    put_palm_and_fingers(model.fingers, model.wrist, model.plane_x, r, put);

    const auto& t = model.thumb;
    // The exo PIP link origin from the rotations along CMP, CMR, MCP; the CMP origin is fixed in palm_link.
    V pip_origin = t.cmp_origin;
    for (const auto& [link, offset] :
         { std::pair{ kThumbCmp, t.chain_offsets[0] }, std::pair{ kThumbCmr, t.chain_offsets[1] },
           std::pair{ kThumbMcp, t.chain_offsets[2] } })
        pip_origin = add(pip_origin, mv(r[link], offset));
    // Metacarpal: the rigid bone from the CMC pointing at the MCP point the PIP link carries.
    const V metacarpal = unit(sub(add(pip_origin, mv(r[kThumbPip], t.mcp_in_pip)), t.cmc));
    const V mcp = add(t.cmc, scale(metacarpal, t.metacarpal_length));
    // Proximal phalanx rigid in the PIP link frame, distal phalanx rigid in the DIP link frame.
    const V ip_in_pip = mv(mul(transpose(t.flat_rotations[1]), t.flat_rotations[2]), t.ip_in_dip);
    const V ip = add(mcp, mv(r[kThumbPip], add(t.chain_offsets[3], sub(ip_in_pip, t.mcp_in_pip))));
    const V tip = add(ip, mv(r[kThumbDip], sub(t.tip_in_dip, t.ip_in_dip)));
    constexpr std::array<SdkPoint, 3> kCarriers{ kThumbCmr, kThumbPip, kThumbDip };
    const std::array<V, 4> points{ t.cmc, mcp, ip, tip };
    const std::array<V, 3> directions{ metacarpal, unit(sub(ip, mcp)), unit(sub(tip, ip)) };
    for (std::size_t joint = 0; joint < points.size(); ++joint)
    {
        const std::size_t bone = std::min<std::size_t>(joint, 2);
        const M relative = mul(r[kCarriers[bone]], transpose(t.flat_rotations[bone]));
        put(core::HandJoint_THUMB_METACARPAL + joint, points[joint],
            frame(scale(directions[bone], -1), mv(relative, t.dorsal[bone])));
    }
    return out;
}

} // namespace plugins::revohuman
