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

void evaluate_pose(const Skeleton& skeleton, const AnimationClip& clip, float time_s,
                   std::span<math::Matrix4x4> out_skinning) noexcept {
    const std::size_t bone_count = skeleton.parents.size();
    const float t = clip.duration > 1e-6F ? std::fmod(time_s, clip.duration) : 0.0F;

    std::vector<math::Matrix4x4> world(bone_count);
    for (std::size_t i = 0; i < bone_count; ++i) {
        math::Vector4 translation;
        math::Quaternion rotation;
        if (i < clip.tracks.size()) {
            sample_track(clip.tracks[i], t, translation, rotation);
        } else {
            translation = {0, 0, 0, 0};
            rotation = math::Quaternion::identity();
        }
        const math::Matrix4x4 local = translation_matrix(translation) * rotation.to_matrix();
        const std::int32_t parent = skeleton.parents[i];
        world[i] = parent >= 0 ? world[static_cast<std::size_t>(parent)] * local : local;
    }
    for (std::size_t i = 0; i < bone_count; ++i) {
        out_skinning[i] = world[i] * skeleton.inverse_bind[i];
    }
}

} // namespace vulcanGE::anim
