// Real demo assets: exercise the production importer across every clip, not
// only the small procedural glTF fixture. These are headless CPU tests.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include <vge/anim/animation.hpp>
#include <vge/asset/gltf.hpp>

using namespace vulcanGE;

namespace {

void check_demo_asset(const char* relative_path, std::size_t expected_clips,
                      std::size_t expected_vertices, std::size_t expected_indices,
                      std::span<const char* const> required_clips) {
    auto scene = asset::load_gltf_skinned(std::string(VGE_DEMO_ASSET_DIR) + "/" + relative_path);
    REQUIRE_MESSAGE(scene.has_value(), scene.error());
    REQUIRE(scene->clips.size() == expected_clips);
    REQUIRE(!scene->skeleton.parents.empty());
    CHECK(scene->mesh.vertices.size() == expected_vertices * 8);
    CHECK(scene->mesh.skin.size() == expected_vertices * 8);
    CHECK(scene->mesh.indices.size() == expected_indices);
    for (const char* name : required_clips) {
        const anim::AnimationClip* clip = scene->find_clip(name);
        REQUIRE_MESSAGE(clip != nullptr, name);
        CHECK_MESSAGE(clip->duration > 0.0F, name);
    }

    const std::size_t bones = scene->skeleton.parents.size();
    for (std::size_t v = 0; v < expected_vertices; ++v) {
        float weight_sum = 0.0F;
        for (std::size_t k = 0; k < 4; ++k) {
            CHECK(scene->mesh.skin[v * 8 + k] < bones);
            float weight = 0.0F;
            const std::uint32_t bits = scene->mesh.skin[v * 8 + 4 + k];
            std::memcpy(&weight, &bits, sizeof(weight));
            CHECK(std::isfinite(weight));
            CHECK(weight >= 0.0F);
            weight_sum += weight;
        }
        CHECK(weight_sum == doctest::Approx(1.0F).epsilon(1e-4));
    }
    std::vector<math::Matrix4x4> skinning(bones);
    anim::LocalPose pose;
    for (const anim::AnimationClip& clip : scene->clips) {
        REQUIRE(clip.tracks.size() == bones);
        CHECK_MESSAGE(clip.duration >= 0.0F, clip.name); // static pose clips may be zero
        const float sample_times[] = {0.0F, clip.duration * 0.5F,
                                      std::max(0.0F, clip.duration - 1e-4F)};
        for (const float time : sample_times) {
            anim::sample_local_pose(scene->skeleton, clip, time, pose);
            anim::compose_skinning(scene->skeleton, pose, skinning);
            const bool finite = std::ranges::all_of(skinning, [](const math::Matrix4x4& m) {
                return std::ranges::all_of(m.cols, [](const math::Vector4& c) {
                    return std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z) &&
                           std::isfinite(c.w);
                });
            });
            CHECK_MESSAGE(finite, clip.name);
        }
    }
}

} // namespace

TEST_CASE("DemoAssets: Fox survey/walk/run clips import and evaluate") {
    constexpr const char* names[] = {"Survey", "Walk", "Run"};
    check_demo_asset("Fox/Fox.glb", 3, 1728, 1728, names);
}

TEST_CASE("DemoAssets: KayKit Mage locomotion, floor sitting and actions import") {
    constexpr const char* names[] = {"Idle",          "Walking_A",       "Running_A",
                                     "Sit_Floor_Down", "Sit_Floor_Idle",  "Sit_Floor_StandUp",
                                     "Cheer",          "Hit_A"};
    check_demo_asset("KayKit/Mage.glb", 76, 5279, 17049, names);
}

TEST_CASE("DemoAssets: Mage alternate rigid attachments can be excluded by name") {
    constexpr std::string_view excluded[] = {"Spellbook", "Spellbook_open", "2H_Staff"};
    const auto scene = asset::load_gltf_skinned(std::string(VGE_DEMO_ASSET_DIR) +
                                                    "/KayKit/Mage.glb",
                                                0, excluded);
    REQUIRE_MESSAGE(scene.has_value(), scene.error());
    CHECK(scene->mesh.vertices.size() == 3964 * 8);
    CHECK(scene->mesh.indices.size() == 13977);
    CHECK(scene->clips.size() == 76); // Attachment selection never changes clips.
}

TEST_CASE("DemoAssets: Quaternius Robot locomotion, sitting and dance import") {
    constexpr const char* names[] = {"Robot_Idle",    "Robot_Walking", "Robot_Running",
                                     "Robot_Sitting", "Robot_Standing", "Robot_Dance",
                                     "Robot_Wave",    "Robot_Punch"};
    check_demo_asset("Quaternius/Robot.glb", 14, 7068, 9714, names);
}
