#pragma once

// vge::anim — skeletal pose evaluation (Plan §10.1).
//
// CPU-side animation core: a Skeleton (topologically sorted bones, parents
// first) plus an AnimationClip (per-bone translation/rotation keyframe
// tracks). evaluate_pose() samples the clip at time t (looped), composes
// world transforms down the hierarchy and outputs skinning matrices
// (world * inverse_bind) ready for the GPU compute skinning pass
// (LBS, §10.2; DQS is a roadmap upgrade). Scale tracks, blend spaces,
// retargeting and clip compression are §10.3 roadmap items.

#include <cstdint>
#include <span>
#include <vector>

#include <vge/math/matrix4x4.hpp>
#include <vge/math/quaternion.hpp>
#include <vge/math/vector4.hpp>

namespace vulcanGE::anim {

struct Skeleton {
    std::vector<std::int32_t> parents;         // -1 = root; parents precede children
    std::vector<math::Matrix4x4> bind_local;   // bind-pose local transform per bone
    std::vector<math::Matrix4x4> inverse_bind; // inverse of bind-pose world per bone
};

// Builds the skeleton and derives inverse-bind matrices from the bind-pose
// local transforms.
[[nodiscard]] Skeleton make_skeleton(std::vector<std::int32_t> parents,
                                     std::vector<math::Matrix4x4> bind_local);

struct BoneTrack {
    std::vector<float> times;                    // sorted, seconds
    std::vector<math::Vector4> translations;     // per key (w ignored)
    std::vector<math::Quaternion> rotations;     // per key
};

struct AnimationClip {
    std::vector<BoneTrack> tracks; // one per bone (empty track = bind pose)
    float duration = 0.0F;         // seconds; 0 = static
};

// Samples the clip at `time_s` (looped over the clip duration) and writes
// one skinning matrix per bone: skin[i] = world[i] * inverse_bind[i].
// `out_skinning` must have room for skeleton.parents.size() matrices.
void evaluate_pose(const Skeleton& skeleton, const AnimationClip& clip, float time_s,
                   std::span<math::Matrix4x4> out_skinning) noexcept;

} // namespace vulcanGE::anim
