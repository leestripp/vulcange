#pragma once

// vge::render::terrain — camera-distance quadtree LOD (Plan §9.1).
//
// The terrain ground plane is recursively split into a quadtree driven by
// camera distance: LOD = clamp(floor(-log2(d / R_base)), 0, max_level) with
// d measured to the node's closest point. (The plan formula uses the chunk
// centre; closest-point distance is the standard correction — with centre
// distance a camera standing next to a huge node's centre would leave it
// coarse, because d stays large even though the node edge touches the
// camera.) The CPU produces a flat node list each frame; the GPU task
// shader frustum-culls the nodes and the mesh shader generates one
// displaced grid patch per node (GPU heightmap tessellation). Full
// GPU-side quadtree evaluation and RVT physical-cache streaming (16-layer
// 8192x8192) are roadmap items; layer blending here is slope/altitude
// rules in the G-Buffer fragment stage.

#include <cstdint>
#include <vector>

namespace vulcanGE::render {

struct TerrainNode {
    float origin_x = 0.0F; // world-space min corner (m)
    float origin_z = 0.0F;
    float size = 0.0F;     // edge length (m)
    std::uint32_t level = 0;
};

struct TerrainQuadtreeDesc {
    float world_extent = 8192.0F;    // terrain covers [-extent/2, +extent/2]^2
    std::uint32_t max_level = 8;     // finest chunk edge = extent / 2^max_level
    float lod_base_distance = 0.0F;  // R_base; <= 0 defaults to world_extent
};

// Plan §9.1: LOD = clamp(floor(-log2(d / R_base)), 0, max_level).
[[nodiscard]] std::uint32_t terrain_lod_for_distance(float distance, float r_base,
                                                     std::uint32_t max_level) noexcept;

// Builds the camera-centric LOD node list: recursive split while the node's
// desired LOD exceeds its level. The output tiles the world rect exactly
// (sum of node areas == world_extent^2).
[[nodiscard]] std::vector<TerrainNode> build_terrain_nodes(const TerrainQuadtreeDesc& desc,
                                                           float camera_x, float camera_z);

} // namespace vulcanGE::render
