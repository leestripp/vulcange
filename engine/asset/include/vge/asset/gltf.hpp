#pragma once

// vge::asset::gltf — glTF 2.0 skinned mesh import (Plan §12, Phase 4).
// Loads the first skinned mesh primitive + skin + animation of a GLB into
// engine-native types: the 8-float vertex layout (pos/normal/uv), 8-uint
// skin attributes (4 joint indices + 4 weight bit patterns), an
// anim::Skeleton, and an anim::AnimationClip consumable by evaluate_pose().
// Assets are engine-convention: Y-up, meters (the Blender exporter applies
// the Z-up conversion at cook time, §13.6). fastgltf types never leave the
// implementation.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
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
    anim::AnimationClip clip; // first animation in the file
};

[[nodiscard]] std::expected<SkinnedScene, std::string>
load_gltf_skinned(const std::filesystem::path& path);

} // namespace vulcanGE::asset
