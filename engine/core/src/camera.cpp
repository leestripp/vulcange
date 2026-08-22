#include <vge/core/camera.hpp>

#include <cmath>

namespace vulcanGE::core {

namespace {

// Quaternion from an orthonormal basis (columns right/up/backward).
// Shepperd's method — branch on the largest diagonal term for stability.
[[nodiscard]] math::Quaternion quat_from_basis(const math::Vector4& r, const math::Vector4& u,
                                               const math::Vector4& b) {
    const float m00 = r.x, m01 = u.x, m02 = b.x;
    const float m10 = r.y, m11 = u.y, m12 = b.y;
    const float m20 = r.z, m21 = u.z, m22 = b.z;
    const float trace = m00 + m11 + m22;
    math::Quaternion q;
    if (trace > 0.0F) {
        const float s = std::sqrt(trace + 1.0F) * 2.0F;
        q = {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s * 0.25F};
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0F + m00 - m11 - m22) * 2.0F;
        q = {s * 0.25F, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0F + m11 - m00 - m22) * 2.0F;
        q = {(m01 + m10) / s, s * 0.25F, (m12 + m21) / s, (m02 - m20) / s};
    } else {
        const float s = std::sqrt(1.0F + m22 - m00 - m11) * 2.0F;
        q = {(m02 + m20) / s, (m12 + m21) / s, s * 0.25F, (m10 - m01) / s};
    }
    return q.normalized();
}

} // namespace

Camera Camera::look_at(const math::Vector4& eye, const math::Vector4& target,
                       const math::Vector4& up) {
    // Same basis convention as Matrix4x4::look_at_rh (§3.2).
    const math::Vector4 f = (target - eye).normalized3();
    const math::Vector4 s = f.cross3(up).normalized3();
    const math::Vector4 u = s.cross3(f);
    Camera cam;
    cam.position = eye;
    cam.orientation = quat_from_basis(s, u, -f); // camera +Z is backward
    return cam;
}

math::Matrix4x4 Camera::view() const {
    // view = R^-1 * translate(-p) = R^T * translate(-p) for unit quats.
    // Rotation block is R^T; the translation column is R^T*(-p), i.e.
    // t_i = -dot(R.cols[i], p) — columns of R, NOT of R^T.
    const math::Matrix4x4 r = orientation.to_matrix();
    math::Matrix4x4 v = orientation.conjugate().to_matrix();
    v.cols[3] = {-r.cols[0].dot3(position), -r.cols[1].dot3(position),
                 -r.cols[2].dot3(position), 1.0F};
    return v;
}

math::Matrix4x4 Camera::proj() const {
    return math::Matrix4x4::perspective_vulkan(fov_y, aspect, near_plane);
}

} // namespace vulcanGE::core
