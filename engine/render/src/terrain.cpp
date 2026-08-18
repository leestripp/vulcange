#include <vge/render/terrain.hpp>

#include <algorithm>
#include <cmath>

namespace vulcanGE::render {

std::uint32_t terrain_lod_for_distance(float distance, float r_base,
                                       std::uint32_t max_level) noexcept {
    const float d = std::max(distance, 1e-3F); // log2(0) is undefined
    if (d >= r_base) {
        return 0;
    }
    const float l = std::floor(-std::log2(d / r_base));
    const auto level = static_cast<std::uint32_t>(std::max(l, 0.0F));
    return std::min(level, max_level);
}

namespace {

void split_recursive(std::vector<TerrainNode>& out, float ox, float oz, float size,
                     std::uint32_t level, std::uint32_t max_level, float r_base, float cx,
                     float cz) {
    // Closest-point (AABB) distance from the camera to the node rect.
    const float dx = std::max({ox - cx, 0.0F, cx - (ox + size)});
    const float dz = std::max({oz - cz, 0.0F, cz - (oz + size)});
    const float d = std::hypot(dx, dz);
    const std::uint32_t desired = terrain_lod_for_distance(d, r_base, max_level);
    if (level >= desired) {
        out.push_back({ox, oz, size, level});
        return;
    }
    const float half = size * 0.5F;
    split_recursive(out, ox, oz, half, level + 1, max_level, r_base, cx, cz);
    split_recursive(out, ox + half, oz, half, level + 1, max_level, r_base, cx, cz);
    split_recursive(out, ox, oz + half, half, level + 1, max_level, r_base, cx, cz);
    split_recursive(out, ox + half, oz + half, half, level + 1, max_level, r_base, cx, cz);
}

} // namespace

std::vector<TerrainNode> build_terrain_nodes(const TerrainQuadtreeDesc& desc, float camera_x,
                                             float camera_z) {
    const float r_base =
        desc.lod_base_distance > 0.0F ? desc.lod_base_distance : desc.world_extent;
    std::vector<TerrainNode> out;
    split_recursive(out, -desc.world_extent * 0.5F, -desc.world_extent * 0.5F,
                    desc.world_extent, 0, desc.max_level, r_base, camera_x, camera_z);
    return out;
}

} // namespace vulcanGE::render
