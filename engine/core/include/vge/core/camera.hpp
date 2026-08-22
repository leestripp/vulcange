#pragma once

// vge::core::Camera — Plan §4.6.
// One resolved camera per viewport: position/orientation, lens (FOV, near),
// exposure. View matrices are always computed camera-relative — the GPU
// never sees absolute world coordinates. The 64-bit cell + float offset
// floating origin (rebase at ~8 km crossings) lands with the scene graph
// (§4.2); this type already keeps positions as local float offsets so the
// rebase is a data change, not an API change.

#include <vge/math/math.hpp>

namespace vulcanGE::core {

struct Camera {
    math::Vector4 position{0.0F, 0.0F, 0.0F, 1.0F};
    math::Quaternion orientation = math::Quaternion::identity();
    float fov_y = 1.0472F;              // radians
    float aspect = 16.0F / 9.0F;
    float near_plane = 0.1F;            // reverse-Z: far plane is infinite (§3.3)
    float exposure = 1.0F;

    // Position/orientation looking from `eye` at `target`, world-up `up`.
    // Lens fields keep their defaults; set fov_y/aspect/near_plane after.
    [[nodiscard]] static Camera look_at(const math::Vector4& eye, const math::Vector4& target,
                                        const math::Vector4& up);

    [[nodiscard]] math::Matrix4x4 view() const;      // camera-relative, RH
    [[nodiscard]] math::Matrix4x4 proj() const;      // infinite reverse-Z Vulkan
    [[nodiscard]] math::Matrix4x4 view_proj() const { return proj() * view(); }

    // World-space basis vectors (right-handed: forward is view-space -Z).
    [[nodiscard]] math::Vector4 forward() const { return orientation.rotate({0, 0, -1, 0}); }
    [[nodiscard]] math::Vector4 right() const { return orientation.rotate({1, 0, 0, 0}); }
    [[nodiscard]] math::Vector4 up() const { return orientation.rotate({0, 1, 0, 0}); }
};

} // namespace vulcanGE::core
