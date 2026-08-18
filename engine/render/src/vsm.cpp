#include <vge/render/vsm.hpp>

#include <algorithm>
#include <cmath>

namespace vulcanGE::render {

math::Matrix4x4 compute_vsm_base_vp(const math::Vector4& light_dir,
                                    const math::Vector4& aabb_min,
                                    const math::Vector4& aabb_max,
                                    float caster_margin) noexcept {
    // Light view: RH look-at from far along -light_dir onto the AABB centroid.
    const math::Vector4 centroid = (aabb_min + aabb_max) * 0.5F;
    const math::Vector4 up =
        std::abs(light_dir.y) > 0.99F ? math::Vector4{0, 0, 1, 0} : math::Vector4{0, 1, 0, 0};
    const math::Vector4 eye = centroid - light_dir * 100.0F;
    const math::Matrix4x4 light_view = math::Matrix4x4::look_at_rh(eye, centroid, up);

    // Light-space AABB of the scene bounds; expand the depth range towards
    // the light so casters outside the AABB (above it) still occlude.
    float min_x = 1e30F, max_x = -1e30F;
    float min_y = 1e30F, max_y = -1e30F;
    float min_z = 1e30F, max_z = -1e30F;
    for (std::uint32_t i = 0; i < 8; ++i) {
        const math::Vector4 corner{(i & 1u) != 0u ? aabb_max.x : aabb_min.x,
                                   (i & 2u) != 0u ? aabb_max.y : aabb_min.y,
                                   (i & 4u) != 0u ? aabb_max.z : aabb_min.z, 1.0F};
        const math::Vector4 ls = light_view.transform(corner);
        min_x = std::min(min_x, ls.x); max_x = std::max(max_x, ls.x);
        min_y = std::min(min_y, ls.y); max_y = std::max(max_y, ls.y);
        min_z = std::min(min_z, ls.z); max_z = std::max(max_z, ls.z);
    }
    // RH view: geometry in front has z < 0; depth = -z. near/far from the
    // light's near plane, margin towards the light (smaller depth).
    const float depth_near = -max_z - caster_margin;
    const float depth_far = -min_z + caster_margin;
    return math::Matrix4x4::ortho_vulkan(min_x, max_x, min_y, max_y,
                                         std::max(depth_near, 0.1F), depth_far) *
           light_view;
}

math::Matrix4x4 vsm_page_vp(const math::Matrix4x4& base_vp, std::uint32_t page_x,
                            std::uint32_t page_y) noexcept {
    // Clip-space affine remap: base ndc [-1,1] -> page-local [-1,1]. Page
    // (px, py) covers base uv [px/128, (px+1)/128), i.e. ndc offset:
    //   x' = 128 * x + (127 - 2*px)
    const float s = static_cast<float>(vsm_pages_per_axis);
    math::Matrix4x4 m = math::Matrix4x4::identity();
    m.cols[0].x = s;
    m.cols[1].y = s;
    m.cols[3].x = (s - 1.0F) - 2.0F * static_cast<float>(page_x);
    m.cols[3].y = (s - 1.0F) - 2.0F * static_cast<float>(page_y);
    return m * base_vp;
}

} // namespace vulcanGE::render
