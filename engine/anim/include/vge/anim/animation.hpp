#pragma once

// vge::anim — skeletal pose evaluation and local-pose blending (Plan §10).
//
// CPU-side animation core: a Skeleton (topologically sorted bones, parents
// first) plus AnimationClip keyframe tracks. sample_local_pose() fills a
// reusable TRS pose; blend_local_poses() interpolates independent poses before
// hierarchy composition; compose_skinning() emits world * inverse_bind matrices
// for GPU Linear Blend Skinning. State machines, blend spaces, scale tracks,
// retargeting and compression remain roadmap items.

#include <cstdint>
#include <span>
#include <string>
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
    std::vector<BoneTrack> tracks; // one per bone (empty track = identity local)
    float duration = 0.0F;         // seconds; 0 = static
    std::string name;              // stable asset-defined clip ID
};

// Bone-local transforms. Reusing this object across frames preserves vector
// capacity. Scale is currently unit-scale because clip scale tracks are not yet
// imported; keeping it in the pose makes the blending boundary TRS-complete.
struct LocalPose {
    std::vector<math::Vector4> translations;
    std::vector<math::Quaternion> rotations;
    std::vector<math::Vector4> scales; // xyz scale (w ignored)
};

enum class ClipTimeMode : std::uint8_t { loop, clamp };

// Samples a clip at time_s into bone-local TRS. Loop wraps over duration;
// clamp holds the exact final key (including time_s == duration) for one-shots.
// The output vectors are resized to the skeleton's bone count.
void sample_local_pose(const Skeleton& skeleton, const AnimationClip& clip, float time_s,
                       LocalPose& out_pose,
                       ClipTimeMode time_mode = ClipTimeMode::loop) noexcept;

// Blends two poses with weight clamped to [0, 1]: 0 = from, 1 = to. Rotation
// interpolation is shortest-path normalized nlerp. All three pose sizes must
// match; out_pose may alias either input for interrupted-transition snapshots.
void blend_local_poses(const LocalPose& from, const LocalPose& to, float weight,
                       LocalPose& out_pose) noexcept;

// Composes a local pose down the hierarchy and writes one skinning matrix per
// bone. The pose sizes and output span must cover skeleton.parents.size().
void compose_skinning(const Skeleton& skeleton, const LocalPose& pose,
                      std::span<math::Matrix4x4> out_skinning) noexcept;

enum class CrossfadeCurve : std::uint8_t { linear, smooth_step };

// Timed transition from a snapshot of the currently displayed pose to a target
// pose sampled by the caller. Restarting from the latest output makes an
// interrupted transition continuous instead of snapping to a clip's old pose.
class PoseCrossfade {
public:
    void start(const LocalPose& displayed_pose, float duration_s,
               CrossfadeCurve curve = CrossfadeCurve::linear) noexcept;
    void cancel() noexcept;

    // Advances by non-negative simulation dt and writes the displayed pose.
    // Negative dt is ignored. The output may alias target_pose. Once complete,
    // the target passes through directly until the next start().
    void advance(const LocalPose& target_pose, float dt_s, LocalPose& out_pose) noexcept;

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] float progress() const noexcept;
    [[nodiscard]] float weight() const noexcept;

private:
    LocalPose source_;
    float duration_ = 0.0F;
    float elapsed_ = 0.0F;
    CrossfadeCurve curve_ = CrossfadeCurve::linear;
    bool active_ = false;
};

enum class PlaybackMode : std::uint8_t { loop, once };

// Clip-aware playback with reusable pose storage and interruptible crossfades.
// Clip and skeleton lifetimes are owned by the caller and must exceed use.
class AnimationPlayer {
public:
    // Immediate selection; any active crossfade is cancelled.
    void play(const AnimationClip& clip, PlaybackMode mode = PlaybackMode::loop,
              float start_time_s = 0.0F) noexcept;

    // Starts from the last displayed pose. A zero duration or first play is
    // immediate. One-shot targets clamp at their final key and report finished.
    void transition_to(const AnimationClip& clip, float duration_s,
                       PlaybackMode mode = PlaybackMode::loop,
                       CrossfadeCurve curve = CrossfadeCurve::smooth_step,
                       float start_time_s = 0.0F) noexcept;

    // Advances on the caller's fixed simulation dt and returns internal storage,
    // valid until the next call. No per-frame pose allocation after warm-up.
    const LocalPose& update(const Skeleton& skeleton, float dt_s) noexcept;

    [[nodiscard]] const LocalPose& pose() const noexcept { return displayed_pose_; }
    [[nodiscard]] const AnimationClip* current_clip() const noexcept { return clip_; }
    [[nodiscard]] PlaybackMode mode() const noexcept { return mode_; }
    [[nodiscard]] float time() const noexcept { return time_; }
    [[nodiscard]] bool transitioning() const noexcept { return crossfade_.active(); }
    [[nodiscard]] float transition_progress() const noexcept { return crossfade_.progress(); }
    [[nodiscard]] bool finished() const noexcept;

private:
    const AnimationClip* clip_ = nullptr;
    PlaybackMode mode_ = PlaybackMode::loop;
    float time_ = 0.0F;
    bool has_pose_ = false;
    LocalPose target_pose_;
    LocalPose displayed_pose_;
    PoseCrossfade crossfade_;
};

// Compatibility convenience API: sample one clip and compose its skinning
// matrices. New blending code should reuse LocalPose objects via the API above.
void evaluate_pose(const Skeleton& skeleton, const AnimationClip& clip, float time_s,
                   std::span<math::Matrix4x4> out_skinning) noexcept;

} // namespace vulcanGE::anim
