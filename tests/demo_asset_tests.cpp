// Real demo assets: exercise the production importer across every clip, not
// only the small procedural glTF fixture. These are headless CPU tests.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include <vge/anim/animation.hpp>
#include <vge/asset/gltf.hpp>

using namespace vulcanGE;

namespace {

void check_demo_asset(const char* relative_path, std::size_t expected_clips,
                      std::span<const char* const> required_clips) {
    auto scene = asset::load_gltf_skinned(std::string(VGE_DEMO_ASSET_DIR) + "/" + relative_path);
    REQUIRE_MESSAGE(scene.has_value(), scene.error());
    REQUIRE(scene->clips.size() == expected_clips);
    REQUIRE(!scene->skeleton.parents.empty());
    for (const char* name : required_clips) {
        const anim::AnimationClip* clip = scene->find_clip(name);
        REQUIRE_MESSAGE(clip != nullptr, name);
        CHECK_MESSAGE(clip->duration > 0.0F, name);
    }

    const std::size_t bones = scene->skeleton.parents.size();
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
    check_demo_asset("Fox/Fox.glb", 3, names);
}

TEST_CASE("DemoAssets: KayKit Mage locomotion, floor sitting and actions import") {
    constexpr const char* names[] = {"Idle",          "Walking_A",       "Running_A",
                                     "Sit_Floor_Down", "Sit_Floor_Idle",  "Sit_Floor_StandUp",
                                     "Cheer",          "Hit_A"};
    check_demo_asset("KayKit/Mage.glb", 76, names);
}

TEST_CASE("DemoAssets: Quaternius Robot locomotion, sitting and dance import") {
    constexpr const char* names[] = {"Robot_Idle",    "Robot_Walking", "Robot_Running",
                                     "Robot_Sitting", "Robot_Standing", "Robot_Dance",
                                     "Robot_Wave",    "Robot_Punch"};
    check_demo_asset("Quaternius/Robot.glb", 14, names);
}
