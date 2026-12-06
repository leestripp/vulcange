#pragma once

// vge::asset::gltf — glTF 2.0 skinned mesh import (Plan §12, Phase 4).
// Loads the first skin, its smooth-skinned primitives, rigid mesh nodes
// parented to joints, and every animation of a GLB into engine-native types:
// the 8-float vertex layout (pos/normal/uv), 8-uint
// skin attributes (4 joint indices + 4 weight bit patterns), an
// anim::Skeleton, and an anim::AnimationClip consumable by evaluate_pose().
// Assets are engine-convention: Y-up, meters (the Blender exporter applies
// the Z-up conversion at cook time, §13.6). fastgltf types never leave the
// implementation.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <vge/anim/animation.hpp>

namespace vulcanGE::asset {

struct SkinnedMesh {
    std::vector<float> vertices;         // 8 floats per vertex: pos, normal, uv
    std::vector<std::uint32_t> skin;     // 8 uints per vertex: 4 joints + 4 weight bits
    std::vector<std::uint32_t> indices;
};

struct SkinnedScene {
    SkinnedMesh mesh;
    anim::Skeleton skeleton;
    std::vector<anim::AnimationClip> clips; // all source animations, in asset order
    std::size_t clip_index = 0;             // active index selected at load/runtime

    [[nodiscard]] const anim::AnimationClip* active_clip() const noexcept;
    [[nodiscard]] const anim::AnimationClip* find_clip(std::string_view name) const noexcept;
    bool select_clip(std::string_view name) noexcept;

    // World transform of the skeleton root's ancestors (e.g. the glTF
    // "Armature" node's scale/rotation). Per the glTF spec a skinned mesh
    // ignores its own node transform, so this must be applied by the caller
    // as part of the model matrix when drawing.
    math::Matrix4x4 root_transform;
};

// Imports every animation with its source name (or "animation_N" when unnamed).
// animation_index selects active_clip() (0 = first); select_clip() switches by ID.
// Duplicate source names are rejected so IDs remain unambiguous. Callers may
// exclude named rigid nodes to select one of an asset's alternate attachments;
// exclusions never affect smooth-skinned geometry or animation tracks.
[[nodiscard]] std::expected<SkinnedScene, std::string>
load_gltf_skinned(const std::filesystem::path& path, std::size_t animation_index = 0,
                  std::span<const std::string_view> excluded_rigid_nodes = {});

} // namespace vulcanGE::asset
