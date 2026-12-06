#include <vge/anim/animation.hpp>

#include <algorithm>
#include <cmath>

namespace vulcanGE::anim {

namespace {

[[nodiscard]] math::Matrix4x4 translation_matrix(const math::Vector4& t) noexcept {
    math::Matrix4x4 m = math::Matrix4x4::identity();
    m.cols[3].x = t.x;
    m.cols[3].y = t.y;
    m.cols[3].z = t.z;
    return m;
}

// Samples a track at time t: linear translation, nlerp rotation. t is
// clamped into the track range (the caller loops over the clip duration).
void sample_track(const BoneTrack& track, float t, math::Vector4& out_translation,
                  math::Quaternion& out_rotation) noexcept {
    if (track.times.empty()) {
        out_translation = {0, 0, 0, 0};
        out_rotation = math::Quaternion::identity();
        return;
    }
    const auto it = std::lower_bound(track.times.begin(), track.times.end(), t);
    const std::size_t next = static_cast<std::size_t>(it - track.times.begin());
    if (next == 0) {
        out_translation = track.translations.front();
        out_rotation = track.rotations.front();
        return;
    }
    if (next >= track.times.size()) {
        out_translation = track.translations.back();
        out_rotation = track.rotations.back();
        return;
    }
    const std::size_t prev = next - 1;
    const float span = track.times[next] - track.times[prev];
    const float alpha = span > 1e-6F ? (t - track.times[prev]) / span : 0.0F;
    const math::Vector4& a = track.translations[prev];
    const math::Vector4& b = track.translations[next];
    out_translation = a + (b - a) * alpha;
    out_rotation = track.rotations[prev].nlerp(track.rotations[next], alpha);
}

} // namespace

Skeleton make_skeleton(std::vector<std::int32_t> parents,
                       std::vector<math::Matrix4x4> bind_local) {
    Skeleton skel;
    skel.parents = std::move(parents);
    skel.bind_local = std::move(bind_local);
    skel.inverse_bind.resize(skel.parents.size());

    std::vector<math::Matrix4x4> world(skel.parents.size());
    for (std::size_t i = 0; i < skel.parents.size(); ++i) {
        const std::int32_t parent = skel.parents[i];
        world[i] = parent >= 0 ? world[static_cast<std::size_t>(parent)] * skel.bind_local[i]
                               : skel.bind_local[i];
        skel.inverse_bind[i] = world[i].inverse();
    }
    return skel;
}

void sample_local_pose(const Skeleton& skeleton, const AnimationClip& clip, float time_s,
                       LocalPose& out_pose, ClipTimeMode time_mode) noexcept {
    const std::size_t bone_count = skeleton.parents.size();
    float t = 0.0F;
    if (clip.duration > 1e-6F) {
        t = time_mode == ClipTimeMode::loop ? std::fmod(time_s, clip.duration)
                                            : std::clamp(time_s, 0.0F, clip.duration);
        if (t < 0.0F) t += clip.duration; // negative loop time wraps forward
    }
    out_pose.translations.resize(bone_count);
    out_pose.rotations.resize(bone_count);
    out_pose.scales.assign(bone_count, math::Vector4{1, 1, 1, 0});

    for (std::size_t i = 0; i < bone_count; ++i) {
        if (i < clip.tracks.size()) {
            sample_track(clip.tracks[i], t, out_pose.translations[i], out_pose.rotations[i]);
        } else {
            out_pose.translations[i] = {0, 0, 0, 0};
            out_pose.rotations[i] = math::Quaternion::identity();
        }
    }
}

void blend_local_poses(const LocalPose& from, const LocalPose& to, float weight,
                       LocalPose& out_pose) noexcept {
    const float t = std::clamp(weight, 0.0F, 1.0F);
    const std::size_t bone_count = from.translations.size();
    out_pose.translations.resize(bone_count);
    out_pose.rotations.resize(bone_count);
    out_pose.scales.resize(bone_count);
    for (std::size_t i = 0; i < bone_count; ++i) {
        const math::Vector4 translation =
            from.translations[i] + (to.translations[i] - from.translations[i]) * t;
        const math::Quaternion rotation = from.rotations[i].nlerp(to.rotations[i], t);
        const math::Vector4 scale = from.scales[i] + (to.scales[i] - from.scales[i]) * t;
        out_pose.translations[i] = translation;
        out_pose.rotations[i] = rotation;
        out_pose.scales[i] = scale;
    }
}

void PoseCrossfade::start(const LocalPose& displayed_pose, float duration_s,
                          CrossfadeCurve curve) noexcept {
    source_ = displayed_pose;
    duration_ = std::max(0.0F, duration_s);
    elapsed_ = 0.0F;
    curve_ = curve;
    active_ = true;
}

void PoseCrossfade::cancel() noexcept {
    duration_ = 0.0F;
    elapsed_ = 0.0F;
    curve_ = CrossfadeCurve::linear;
    active_ = false;
}

float PoseCrossfade::progress() const noexcept {
    if (duration_ <= 1e-6F) return active_ ? 1.0F : 0.0F;
    return std::clamp(elapsed_ / duration_, 0.0F, 1.0F);
}

float PoseCrossfade::weight() const noexcept {
    const float t = progress();
    return curve_ == CrossfadeCurve::smooth_step ? t * t * (3.0F - 2.0F * t) : t;
}

void PoseCrossfade::advance(const LocalPose& target_pose, float dt_s,
                            LocalPose& out_pose) noexcept {
    if (!active_) {
        out_pose = target_pose;
        return;
    }
    elapsed_ += std::max(0.0F, dt_s);
    if (progress() >= 1.0F) {
        active_ = false;
        out_pose = target_pose;
        return;
    }
    blend_local_poses(source_, target_pose, weight(), out_pose);
}

void AnimationPlayer::play(const AnimationClip& clip, PlaybackMode mode,
                           float start_time_s) noexcept {
    clip_ = &clip;
    mode_ = mode;
    time_ = std::max(0.0F, start_time_s);
    crossfade_.cancel();
}

void AnimationPlayer::transition_to(const AnimationClip& clip, float duration_s,
                                    PlaybackMode mode, CrossfadeCurve curve,
                                    float start_time_s) noexcept {
    if (clip_ == nullptr || !has_pose_ || duration_s <= 1e-6F) {
        play(clip, mode, start_time_s);
        return;
    }
    crossfade_.start(displayed_pose_, duration_s, curve);
    clip_ = &clip;
    mode_ = mode;
    time_ = std::max(0.0F, start_time_s);
}

const LocalPose& AnimationPlayer::update(const Skeleton& skeleton, float dt_s) noexcept {
    if (clip_ == nullptr) return displayed_pose_;
    const float dt = std::max(0.0F, dt_s);
    time_ += dt;
    if (mode_ == PlaybackMode::once) time_ = std::min(time_, clip_->duration);
    sample_local_pose(skeleton, *clip_, time_, target_pose_,
                      mode_ == PlaybackMode::once ? ClipTimeMode::clamp : ClipTimeMode::loop);
    crossfade_.advance(target_pose_, dt, displayed_pose_);
    has_pose_ = true;
    return displayed_pose_;
}

bool AnimationPlayer::finished() const noexcept {
    return clip_ != nullptr && mode_ == PlaybackMode::once && !crossfade_.active() &&
           time_ >= clip_->duration;
}

void compose_skinning(const Skeleton& skeleton, const LocalPose& pose,
                      std::span<math::Matrix4x4> out_skinning) noexcept {
    const std::size_t bone_count = skeleton.parents.size();
    std::vector<math::Matrix4x4> world(bone_count);
    for (std::size_t i = 0; i < bone_count; ++i) {
        math::Matrix4x4 local =
            translation_matrix(pose.translations[i]) * pose.rotations[i].to_matrix();
        for (std::size_t c = 0; c < 3; ++c) {
            const float scale = pose.scales[i][c];
            local.cols[c].x *= scale;
            local.cols[c].y *= scale;
            local.cols[c].z *= scale;
        }
        const std::int32_t parent = skeleton.parents[i];
        world[i] = parent >= 0 ? world[static_cast<std::size_t>(parent)] * local : local;
    }
    for (std::size_t i = 0; i < bone_count; ++i) {
        out_skinning[i] = world[i] * skeleton.inverse_bind[i];
    }
}

void evaluate_pose(const Skeleton& skeleton, const AnimationClip& clip, float time_s,
                   std::span<math::Matrix4x4> out_skinning) noexcept {
    LocalPose pose;
    sample_local_pose(skeleton, clip, time_s, pose);
    compose_skinning(skeleton, pose, out_skinning);
}

} // namespace vulcanGE::anim
