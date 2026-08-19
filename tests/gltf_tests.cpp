// glTF skinned-mesh import (Plan §12, Phase 4): loads the generated
// arm.glb (2-bone skinned cylinder + 90-degree flex clip) through
// vge::asset::load_gltf_skinned and asserts the imported data matches the
// procedural equivalent from anim_tests.cpp — vertex/index counts, skin
// weights, joint hierarchy, inverse-bind matrices, and the evaluated pose
// at mid-clip. Headless (no Vulkan): the render path is covered by the
// anim end-to-end test.

#include <cmath>
#include <cstring>

#include <doctest/doctest.h>

#include <vge/anim/animation.hpp>
#include <vge/asset/gltf.hpp>

using namespace vulcanGE;

namespace {

[[nodiscard]] float weight_bits(std::uint32_t bits) {
    float f;
    static_assert(sizeof(f) == sizeof(bits));
    std::memcpy(&f, &bits, 4);
    return f;
}

} // namespace

TEST_CASE("glTF: arm.glb imports mesh, skin and clip with known values") {
    const auto scene = asset::load_gltf_skinned(std::string(VGE_ASSET_DIR) + "/arm.glb");
    REQUIRE_MESSAGE(scene.has_value(), scene.error());

    // ---- Mesh ----
    CHECK(scene->mesh.vertices.size() == 72 * 8);
    CHECK(scene->mesh.skin.size() == 72 * 8);
    CHECK(scene->mesh.indices.size() == 384);
    // First vertex: (radius, 0, 0), normal +x, full weight on bone 0.
    CHECK(scene->mesh.vertices[0] == doctest::Approx(0.15).epsilon(1e-6));
    CHECK(scene->mesh.vertices[1] == doctest::Approx(0.0));
    CHECK(scene->mesh.vertices[3] == doctest::Approx(1.0)); // normal.x
    CHECK(scene->mesh.skin[0] == 0);                        // joint 0
    CHECK(weight_bits(scene->mesh.skin[4]) == doctest::Approx(1.0));
    // Last vertex (top ring): full weight on bone 1.
    CHECK(scene->mesh.skin[71 * 8 + 1] == 1);
    CHECK(weight_bits(scene->mesh.skin[71 * 8 + 5]) == doctest::Approx(1.0));

    // ---- Skeleton ----
    REQUIRE(scene->skeleton.parents.size() == 2);
    CHECK(scene->skeleton.parents[0] == -1);
    CHECK(scene->skeleton.parents[1] == 0);
    // Elbow inverse-bind maps the joint position to the origin.
    const math::Vector4 pivot = scene->skeleton.inverse_bind[1].transform_point({0, 1, 0, 1});
    CHECK(pivot.x == doctest::Approx(0.0).epsilon(1e-5));
    CHECK(pivot.y == doctest::Approx(0.0).epsilon(1e-5));
    CHECK(pivot.z == doctest::Approx(0.0).epsilon(1e-5));

    // ---- Clip ----
    CHECK(scene->clip.duration == doctest::Approx(1.0));
    REQUIRE(scene->clip.tracks.size() == 2);
    CHECK(scene->clip.tracks[1].times.size() == 2);

    // ---- Pose at mid-clip matches the procedural animation (45 degrees) --
    std::array<math::Matrix4x4, 2> skin{};
    anim::evaluate_pose(scene->skeleton, scene->clip, 0.5F, skin);
    const math::Vector4 tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(tip.x == doctest::Approx(-0.7071).epsilon(1e-3));
    CHECK(tip.y == doctest::Approx(1.7071).epsilon(1e-3));
    // Bind pose (t=0) is the identity for both bones.
    anim::evaluate_pose(scene->skeleton, scene->clip, 0.0F, skin);
    const math::Vector4 bind_tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(bind_tip.x == doctest::Approx(0.0).epsilon(1e-4));
    CHECK(bind_tip.y == doctest::Approx(2.0).epsilon(1e-4));
}

TEST_CASE("glTF: importer reports errors for missing files") {
    const auto scene = asset::load_gltf_skinned("/nonexistent/nope.glb");
    CHECK(!scene.has_value());
}
