#pragma once

// vge::render::vsm — Virtual Shadow Map page-table math (Plan §6.1).
//
// One directional light owns a 16384x16384 virtual shadow map addressed
// through a 128x128-entry page table (128x128-texel pages). A 4096x4096
// physical depth cache backs at most 32x32 = 1024 resident pages. Each frame
// a compute pass marks the virtual pages touched by visible receivers, an
// allocator pass binds newly-requested pages to free physical pages, and only
// those pages are re-rendered with the meshlet caster pipeline (shadow.task /
// shadow.mesh reused verbatim with per-page ortho view-proj blocks).
//
// This header is the CPU side: entry bit packing, the base light view-proj
// covering a world AABB, and the per-page view-proj used to rasterize caster
// clusters into a physical page viewport. Pure math — headless-testable.

#include <cstdint>
#include <utility>

#include <vge/math/matrix4x4.hpp>
#include <vge/math/vector4.hpp>

namespace vulcanGE::render {

// -- Virtual / physical geometry (Plan §6.1) ---------------------------------
inline constexpr std::uint32_t vsm_virtual_resolution = 16384;
inline constexpr std::uint32_t vsm_page_size = 128;
inline constexpr std::uint32_t vsm_pages_per_axis = vsm_virtual_resolution / vsm_page_size;
inline constexpr std::uint32_t vsm_page_count = vsm_pages_per_axis * vsm_pages_per_axis;
inline constexpr std::uint32_t vsm_physical_resolution = 4096;
inline constexpr std::uint32_t vsm_physical_pages_per_axis =
    vsm_physical_resolution / vsm_page_size;
inline constexpr std::uint32_t vsm_physical_page_count =
    vsm_physical_pages_per_axis * vsm_physical_pages_per_axis;

// -- Page-table entry bits (one uint32 per virtual page) ---------------------
inline constexpr std::uint32_t vsm_entry_needed = 0x80000000u;  // requested this frame
inline constexpr std::uint32_t vsm_entry_mapped = 0x40000000u;  // backed by physical page
inline constexpr std::uint32_t vsm_entry_physical_mask = 0x3FFu; // physical page index

[[nodiscard]] constexpr bool vsm_entry_is_mapped(std::uint32_t entry) noexcept {
    return (entry & vsm_entry_mapped) != 0u;
}
[[nodiscard]] constexpr std::uint32_t vsm_entry_physical(std::uint32_t entry) noexcept {
    return entry & vsm_entry_physical_mask;
}
[[nodiscard]] constexpr std::uint32_t vsm_page_index(std::uint32_t page_x,
                                                     std::uint32_t page_y) noexcept {
    return page_y * vsm_pages_per_axis + page_x;
}
[[nodiscard]] constexpr std::pair<std::uint32_t, std::uint32_t>
vsm_page_coords(std::uint32_t page_index) noexcept {
    return {page_index % vsm_pages_per_axis, page_index / vsm_pages_per_axis};
}
[[nodiscard]] constexpr std::pair<std::uint32_t, std::uint32_t>
vsm_physical_coords(std::uint32_t physical_index) noexcept {
    return {physical_index % vsm_physical_pages_per_axis,
            physical_index / vsm_physical_pages_per_axis};
}

// Base light view-proj for a directional light covering a world-space AABB
// (reverse-Z ortho). The virtual page table addresses this projection's full
// [0,1]^2 UV domain at 16384 texels/axis. `caster_margin` expands the depth
// range towards the light so off-AABB casters still occlude.
[[nodiscard]] math::Matrix4x4 compute_vsm_base_vp(const math::Vector4& light_dir,
                                                  const math::Vector4& aabb_min,
                                                  const math::Vector4& aabb_max,
                                                  float caster_margin = 20.0F) noexcept;

// Per-page view-proj for rasterizing casters into one physical page: the
// page's 128x128 virtual-texel rect fills clip space, so rendering with the
// viewport/scissor set to the physical page rect writes exactly that page.
// In base-projection ndc units: x' = 128*x + (127 - 2*page_x), same for y.
[[nodiscard]] math::Matrix4x4 vsm_page_vp(const math::Matrix4x4& base_vp,
                                          std::uint32_t page_x,
                                          std::uint32_t page_y) noexcept;

} // namespace vulcanGE::render
