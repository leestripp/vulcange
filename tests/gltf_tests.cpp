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
    CHECK(scene->mesh.vertices.size() == 75 * 8);
    CHECK(scene->mesh.skin.size() == 75 * 8);
    CHECK(scene->mesh.indices.size() == 387);
    // First vertex: (radius, 0, 0), normal +x, full weight on bone 0.
    CHECK(scene->mesh.vertices[0] == doctest::Approx(0.15).epsilon(1e-6));
    CHECK(scene->mesh.vertices[1] == doctest::Approx(0.0));
    CHECK(scene->mesh.vertices[3] == doctest::Approx(1.0)); // normal.x
    CHECK(scene->mesh.skin[0] == 0);                        // joint 0
    CHECK(weight_bits(scene->mesh.skin[4]) == doctest::Approx(1.0));
    // Last vertex (top ring): full weight on bone 1.
    CHECK(scene->mesh.skin[71 * 8 + 1] == 1);
    CHECK(weight_bits(scene->mesh.skin[71 * 8 + 5]) == doctest::Approx(1.0));
    // Appended rigid elbow marker: bind-world bake includes elbow translation,
    // node translation and 2x scale, with one full-weight elbow joint.
    constexpr std::size_t rigid = 72;
    CHECK(scene->mesh.vertices[rigid * 8 + 0] == doctest::Approx(0.25F));
    CHECK(scene->mesh.vertices[rigid * 8 + 1] == doctest::Approx(1.5F));
    CHECK(scene->mesh.vertices[rigid * 8 + 2] == doctest::Approx(0.0F));
    CHECK(scene->mesh.vertices[(rigid + 1) * 8 + 0] == doctest::Approx(2.25F));
    CHECK(scene->mesh.vertices[(rigid + 2) * 8 + 1] == doctest::Approx(3.5F));
    CHECK(scene->mesh.vertices[rigid * 8 + 5] == doctest::Approx(1.0F)); // normal.z
    CHECK(scene->mesh.skin[rigid * 8 + 0] == 1);
    CHECK(scene->mesh.skin[rigid * 8 + 1] == 0);
    CHECK(weight_bits(scene->mesh.skin[rigid * 8 + 4]) == doctest::Approx(1.0F));
    CHECK(weight_bits(scene->mesh.skin[rigid * 8 + 5]) == doctest::Approx(0.0F));

    // ---- Skeleton ----
    REQUIRE(scene->skeleton.parents.size() == 2);
    CHECK(scene->skeleton.parents[0] == -1);
    CHECK(scene->skeleton.parents[1] == 0);
    // Elbow inverse-bind maps the joint position to the origin.
    const math::Vector4 pivot = scene->skeleton.inverse_bind[1].transform_point({0, 1, 0, 1});
    CHECK(pivot.x == doctest::Approx(0.0).epsilon(1e-5));
    CHECK(pivot.y == doctest::Approx(0.0).epsilon(1e-5));
    CHECK(pivot.z == doctest::Approx(0.0).epsilon(1e-5));

    // ---- Active clip (all clips are covered by the selection test below) ----
    REQUIRE(scene->active_clip() != nullptr);
    const anim::AnimationClip& clip = *scene->active_clip();
    CHECK(clip.name == "flex");
    CHECK(clip.duration == doctest::Approx(1.0));
    REQUIRE(clip.tracks.size() == 2);
    CHECK(clip.tracks[1].times.size() == 2);

    // ---- Pose at mid-clip matches the procedural animation (45 degrees) --
    std::array<math::Matrix4x4, 2> skin{};
    anim::evaluate_pose(scene->skeleton, clip, 0.5F, skin);
    const math::Vector4 tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(tip.x == doctest::Approx(-0.7071).epsilon(1e-3));
    CHECK(tip.y == doctest::Approx(1.7071).epsilon(1e-3));
    const math::Vector4 rigid_point = skin[1].transform_point(
        {scene->mesh.vertices[rigid * 8 + 0], scene->mesh.vertices[rigid * 8 + 1],
         scene->mesh.vertices[rigid * 8 + 2], 1.0F});
    CHECK(rigid_point.x == doctest::Approx(-0.1767767F).epsilon(1e-4));
    CHECK(rigid_point.y == doctest::Approx(1.5303301F).epsilon(1e-4));
    CHECK(rigid_point.z == doctest::Approx(0.0F).epsilon(1e-5));
    // Bind pose (t=0) is the identity for both bones.
    anim::evaluate_pose(scene->skeleton, clip, 0.0F, skin);
    const math::Vector4 bind_tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(bind_tip.x == doctest::Approx(0.0).epsilon(1e-4));
    CHECK(bind_tip.y == doctest::Approx(2.0).epsilon(1e-4));
}

TEST_CASE("glTF: all clips import with stable names and runtime selection") {
    auto scene = asset::load_gltf_skinned(std::string(VGE_ASSET_DIR) + "/arm.glb", 1);
    REQUIRE_MESSAGE(scene.has_value(), scene.error());
    REQUIRE(scene->clips.size() == 3);
    CHECK(scene->clip_index == 1);
    REQUIRE(scene->active_clip() != nullptr);
    CHECK(scene->active_clip()->name == "flex_fast");
    CHECK(scene->active_clip()->duration == doctest::Approx(0.5));
    CHECK(scene->clips[0].name == "flex");
    CHECK(scene->clips[1].name == "flex_fast");
    CHECK(scene->clips[2].name == "animation_2");
    CHECK(scene->find_clip("flex") == &scene->clips[0]);
    CHECK(scene->find_clip("missing") == nullptr);

    CHECK(scene->select_clip("flex"));
    CHECK(scene->clip_index == 0);
    CHECK(scene->active_clip()->duration == doctest::Approx(1.0));
    CHECK(scene->select_clip("animation_2"));
    CHECK(scene->clip_index == 2);
    CHECK(!scene->select_clip("missing"));
    CHECK(scene->clip_index == 2); // failed selection leaves the active clip unchanged

    std::array<math::Matrix4x4, 2> skin{};
    anim::evaluate_pose(scene->skeleton, *scene->active_clip(), 0.5F, skin);
    const math::Vector4 tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(tip.x == doctest::Approx(0.0).epsilon(1e-4));
    CHECK(tip.y == doctest::Approx(2.0).epsilon(1e-4));

    const auto out_of_range =
        asset::load_gltf_skinned(std::string(VGE_ASSET_DIR) + "/arm.glb", 3);
    CHECK(!out_of_range.has_value());

    asset::SkinnedScene empty;
    CHECK(empty.active_clip() == nullptr);
    CHECK(empty.find_clip("flex") == nullptr);
    CHECK(!empty.select_clip("flex"));
}

TEST_CASE("glTF: importer reports errors for missing files") {
    const auto scene = asset::load_gltf_skinned("/nonexistent/nope.glb");
    CHECK(!scene.has_value());
}
