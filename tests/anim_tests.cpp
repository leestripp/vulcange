// Skeletal animation end-to-end (Plan §10): CPU pose evaluation
// (vge::anim: keyframe sampling, hierarchy composition, inverse-bind) ->
// skinning matrix palette upload -> GPU compute Linear Blend Skinning ->
// vertex-pulled skinned mesh into the deferred chain. Headless unit tests
// cover the pose math; the GPU test renders a 2-bone arm at bind pose and
// mid-animation (45 degree elbow bend) and readback-proves the tip moved
// to the rotated position. DQS skinning is a §10.2 roadmap item.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include <doctest/doctest.h>

#include <vge/anim/animation.hpp>
#include <vge/gpu/gpu.hpp>
#include <vge/math/math.hpp>
#include <vge/platform/window.hpp>
#include <vge/render/bindless_table.hpp>
#include <vge/render/csm.hpp>
#include <vge/render/frame_graph.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

namespace {

[[nodiscard]] bool vulkan_available() {
    return gpu::Instance::create({.enable_validation = false}).has_value();
}

// 2-bone arm skeleton: root at the origin, elbow at y=1.
[[nodiscard]] anim::Skeleton make_arm_skeleton() {
    const math::Matrix4x4 root_bind = math::Matrix4x4::identity();
    math::Matrix4x4 elbow_bind = math::Matrix4x4::identity();
    elbow_bind.cols[3].y = 1.0F; // elbow joint at (0, 1, 0)
    return anim::make_skeleton({-1, 0}, {root_bind, elbow_bind});
}

// Elbow flex clip: bone 1 rotates 0 -> 90 degrees about z over 1 second.
[[nodiscard]] anim::AnimationClip make_flex_clip() {
    anim::AnimationClip clip;
    clip.tracks.resize(2);
    clip.tracks[0].times = {0.0F, 1.0F};
    clip.tracks[0].translations = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    clip.tracks[0].rotations = {math::Quaternion::identity(), math::Quaternion::identity()};
    clip.tracks[1].times = {0.0F, 1.0F};
    clip.tracks[1].translations = {{0, 1, 0, 0}, {0, 1, 0, 0}};
    clip.tracks[1].rotations = {
        math::Quaternion::identity(),
        math::Quaternion::from_axis_angle({0, 0, 1, 0}, 1.5707963F)};
    clip.duration = 1.0F;
    return clip;
}

[[nodiscard]] anim::AnimationClip make_static_flex_clip(bool flexed) {
    anim::AnimationClip clip = make_flex_clip();
    const math::Quaternion rotation =
        flexed ? math::Quaternion::from_axis_angle({0, 0, 1, 0}, 1.5707963F)
               : math::Quaternion::identity();
    clip.tracks[1].rotations = {rotation, rotation};
    clip.name = flexed ? "flexed" : "straight";
    return clip;
}

void check_pose_close(const anim::LocalPose& actual, const anim::LocalPose& expected) {
    REQUIRE(actual.translations.size() == expected.translations.size());
    REQUIRE(actual.rotations.size() == expected.rotations.size());
    REQUIRE(actual.scales.size() == expected.scales.size());
    for (std::size_t i = 0; i < actual.rotations.size(); ++i) {
        CHECK(actual.translations[i].approx_equal(expected.translations[i]));
        CHECK(actual.rotations[i].x == doctest::Approx(expected.rotations[i].x));
        CHECK(actual.rotations[i].y == doctest::Approx(expected.rotations[i].y));
        CHECK(actual.rotations[i].z == doctest::Approx(expected.rotations[i].z));
        CHECK(actual.rotations[i].w == doctest::Approx(expected.rotations[i].w));
        CHECK(actual.scales[i].approx_equal(expected.scales[i]));
    }
}

struct FrameUBO {
    math::Matrix4x4 view;
    math::Matrix4x4 proj;
    float light_dir[4];
    float camera_pos[4];
    float frustum_planes[6][4];
    math::Matrix4x4 inv_view_proj;
};

struct SkinningPush {
    std::uint32_t bind_vert_buf;
    std::uint32_t skin_attr_buf;
    std::uint32_t palette_buf;
    std::uint32_t out_vert_buf;
    std::uint32_t vertex_count;
};

struct SkinnedPush { // shared VERTEX|FRAGMENT block (gbuffer.frag prefix)
    float model[16];
    std::uint32_t texture_index;
    std::uint32_t vert_buf;
    std::uint32_t index_buf;
    std::uint32_t pad0;
};

struct LightingPush {
    float splits[4];
    std::uint32_t normal_idx;
    std::uint32_t albedo_idx;
    std::uint32_t material_idx;
    std::uint32_t depth_idx;
    std::uint32_t shadow_idx;
    std::uint32_t light_buf;
    std::uint32_t cluster_buf;
    std::uint32_t lights_buf;
    std::uint32_t light_count;
    std::uint32_t ao_idx;
};

constexpr std::uint32_t invalid_index = 0xFFFFFFFFu;

void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D e) {
    const VkViewport vp{0, 0, static_cast<float>(e.width), static_cast<float>(e.height), 0, 1};
    const VkRect2D sc{{0, 0}, e};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

} // namespace

TEST_CASE("Anim: bind pose yields identity skinning matrices") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    std::array<math::Matrix4x4, 2> skin{};
    anim::evaluate_pose(skel, clip, 0.0F, skin);
    for (const auto& m : skin) {
        for (std::size_t c = 0; c < 4; ++c) {
            for (std::size_t r = 0; r < 4; ++r) {
                const float expected = c == r ? 1.0F : 0.0F;
                CHECK(m.cols[c][static_cast<unsigned>(r)] ==
                      doctest::Approx(expected).epsilon(1e-5));
            }
        }
    }
}

TEST_CASE("Anim: elbow flex rotates points about the joint, not the origin") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    std::array<math::Matrix4x4, 2> skin{};

    // Full 90-degree flex, sampled just before the loop wraps (fmod maps
    // t == duration back to t == 0 — see the loop test).
    anim::evaluate_pose(skel, clip, 0.9999F, skin);
    const math::Vector4 elbow = skin[1].transform_point({0, 1, 0, 1});
    CHECK(elbow.x == doctest::Approx(0.0).epsilon(1e-3)); // pivot stays put
    CHECK(elbow.y == doctest::Approx(1.0).epsilon(1e-3));
    const math::Vector4 tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(tip.x == doctest::Approx(-1.0).epsilon(1e-3)); // rotated about the elbow
    CHECK(tip.y == doctest::Approx(1.0).epsilon(1e-3));

    // Midpoint (t=0.5): 45 degrees.
    anim::evaluate_pose(skel, clip, 0.5F, skin);
    const math::Vector4 mid = skin[1].transform_point({0, 2, 0, 1});
    CHECK(mid.x == doctest::Approx(-0.7071).epsilon(1e-3));
    CHECK(mid.y == doctest::Approx(1.7071).epsilon(1e-3));

    // Root bone is static throughout.
    const math::Vector4 base = skin[0].transform_point({0, 0.5, 0, 1});
    CHECK(base.x == doctest::Approx(0.0).epsilon(1e-5));
    CHECK(base.y == doctest::Approx(0.5).epsilon(1e-5));
}

TEST_CASE("Anim: clip evaluation loops over the duration") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    std::array<math::Matrix4x4, 2> a{};
    std::array<math::Matrix4x4, 2> b{};
    anim::evaluate_pose(skel, clip, 1.5F, a); // 1.5 % 1.0 == 0.5
    anim::evaluate_pose(skel, clip, 0.5F, b);
    for (std::size_t c = 0; c < 4; ++c) {
        CHECK(a[1].cols[c][0] == doctest::Approx(b[1].cols[c][0]).epsilon(1e-5));
        CHECK(a[1].cols[c][1] == doctest::Approx(b[1].cols[c][1]).epsilon(1e-5));
    }
}

TEST_CASE("Anim: local-pose blending interpolates before skinning composition") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    anim::LocalPose straight;
    anim::LocalPose flexed;
    anim::LocalPose blended;
    anim::sample_local_pose(skel, clip, 0.0F, straight);
    anim::sample_local_pose(skel, clip, 0.9999F, flexed);
    anim::blend_local_poses(straight, flexed, 0.5F, blended);

    REQUIRE(blended.translations.size() == 2);
    REQUIRE(blended.rotations.size() == 2);
    REQUIRE(blended.scales.size() == 2);
    const math::Quaternion& q = blended.rotations[1];
    CHECK(std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) ==
          doctest::Approx(1.0F).epsilon(1e-5));

    std::array<math::Matrix4x4, 2> skin{};
    anim::compose_skinning(skel, blended, skin);
    const math::Vector4 tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(tip.x == doctest::Approx(-0.7071).epsilon(1e-3));
    CHECK(tip.y == doctest::Approx(1.7071).epsilon(1e-3));

    // Translation and scale blend in local space alongside rotation.
    flexed.translations[0] = {2, 0, 0, 0};
    flexed.scales[0] = {3, 3, 3, 0};
    anim::blend_local_poses(straight, flexed, 0.5F, blended);
    CHECK(blended.translations[0].x == doctest::Approx(1.0F));
    CHECK(blended.scales[0].x == doctest::Approx(2.0F));
    CHECK(blended.scales[0].y == doctest::Approx(2.0F));
    CHECK(blended.scales[0].z == doctest::Approx(2.0F));
}

TEST_CASE("Anim: local-pose blend clamps endpoints and supports in-place snapshots") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    anim::LocalPose straight;
    anim::LocalPose flexed;
    anim::sample_local_pose(skel, clip, 0.0F, straight);
    anim::sample_local_pose(skel, clip, 0.9999F, flexed);

    anim::LocalPose endpoint;
    anim::blend_local_poses(straight, flexed, -1.0F, endpoint);
    std::array<math::Matrix4x4, 2> skin{};
    anim::compose_skinning(skel, endpoint, skin);
    const math::Vector4 straight_tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(straight_tip.x == doctest::Approx(0.0F).epsilon(1e-3));
    CHECK(straight_tip.y == doctest::Approx(2.0F).epsilon(1e-3));

    anim::blend_local_poses(straight, flexed, 2.0F, endpoint);
    anim::compose_skinning(skel, endpoint, skin);
    const math::Vector4 flexed_tip = skin[1].transform_point({0, 2, 0, 1});
    CHECK(flexed_tip.x == doctest::Approx(-1.0F).epsilon(1e-3));
    CHECK(flexed_tip.y == doctest::Approx(1.0F).epsilon(1e-3));

    anim::LocalPose expected;
    anim::blend_local_poses(straight, flexed, 0.5F, expected);
    anim::LocalPose snapshot = straight;
    anim::blend_local_poses(snapshot, flexed, 0.5F, snapshot);
    for (std::size_t i = 0; i < snapshot.rotations.size(); ++i) {
        CHECK(snapshot.translations[i].approx_equal(expected.translations[i]));
        CHECK(snapshot.rotations[i].x == doctest::Approx(expected.rotations[i].x));
        CHECK(snapshot.rotations[i].y == doctest::Approx(expected.rotations[i].y));
        CHECK(snapshot.rotations[i].z == doctest::Approx(expected.rotations[i].z));
        CHECK(snapshot.rotations[i].w == doctest::Approx(expected.rotations[i].w));
        CHECK(snapshot.scales[i].approx_equal(expected.scales[i]));
    }
}

TEST_CASE("Anim: PoseCrossfade advances with delta time and easing") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    anim::LocalPose straight;
    anim::LocalPose flexed;
    anim::sample_local_pose(skel, clip, 0.0F, straight);
    anim::sample_local_pose(skel, clip, 0.9999F, flexed);

    anim::PoseCrossfade transition;
    CHECK(!transition.active());
    transition.start(straight, 1.0F);
    CHECK(transition.active());
    CHECK(transition.progress() == doctest::Approx(0.0F));

    anim::LocalPose displayed;
    anim::LocalPose expected;
    transition.advance(flexed, 0.25F, displayed);
    CHECK(transition.progress() == doctest::Approx(0.25F));
    CHECK(transition.weight() == doctest::Approx(0.25F));
    anim::blend_local_poses(straight, flexed, 0.25F, expected);
    check_pose_close(displayed, expected);

    transition.advance(flexed, 0.75F, displayed);
    CHECK(!transition.active());
    CHECK(transition.progress() == doctest::Approx(1.0F));
    check_pose_close(displayed, flexed);

    transition.start(straight, 1.0F, anim::CrossfadeCurve::smooth_step);
    transition.advance(flexed, 0.25F, displayed);
    CHECK(transition.weight() == doctest::Approx(0.15625F));
    anim::blend_local_poses(straight, flexed, 0.15625F, expected);
    check_pose_close(displayed, expected);
}

TEST_CASE("Anim: PoseCrossfade interrupts from the displayed pose without snapping") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    anim::LocalPose straight;
    anim::LocalPose flexed;
    anim::sample_local_pose(skel, clip, 0.0F, straight);
    anim::sample_local_pose(skel, clip, 0.9999F, flexed);

    anim::PoseCrossfade transition;
    anim::LocalPose displayed;
    transition.start(straight, 1.0F);
    transition.advance(flexed, 0.3F, displayed);

    transition.start(displayed, 0.5F);
    anim::LocalPose interrupted;
    transition.advance(flexed, 0.0F, interrupted);
    check_pose_close(interrupted, displayed); // no first-frame snap

    anim::LocalPose expected;
    anim::blend_local_poses(displayed, flexed, 0.5F, expected);
    transition.advance(flexed, 0.25F, interrupted);
    check_pose_close(interrupted, expected);

    transition.start(straight, 0.0F);
    transition.advance(flexed, 0.0F, interrupted);
    CHECK(!transition.active());
    check_pose_close(interrupted, flexed);

    transition.start(straight, 1.0F);
    transition.advance(flexed, -1.0F, interrupted);
    CHECK(transition.progress() == doctest::Approx(0.0F));
    check_pose_close(interrupted, straight);
    transition.cancel();
    transition.advance(flexed, 0.0F, interrupted);
    check_pose_close(interrupted, flexed);
}

TEST_CASE("Anim: AnimationPlayer loops and clamps one-shot clips") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    anim::LocalPose expected;
    anim::AnimationPlayer player;

    player.play(clip);
    CHECK(player.current_clip() == &clip);
    CHECK(player.mode() == anim::PlaybackMode::loop);
    anim::sample_local_pose(skel, clip, 0.0F, expected);
    check_pose_close(player.update(skel, 0.0F), expected);
    player.update(skel, 0.5F);
    anim::sample_local_pose(skel, clip, 0.5F, expected);
    check_pose_close(player.pose(), expected);
    player.update(skel, 0.75F); // t=1.25 wraps to 0.25
    anim::sample_local_pose(skel, clip, 0.25F, expected);
    check_pose_close(player.pose(), expected);
    CHECK(!player.finished());

    player.play(clip, anim::PlaybackMode::once, 0.75F);
    player.update(skel, 0.0F);
    CHECK(!player.finished());
    player.update(skel, 0.25F); // exact duration must select the final key, not wrap
    CHECK(player.finished());
    CHECK(player.time() == doctest::Approx(clip.duration));
    anim::sample_local_pose(skel, clip, clip.duration, expected, anim::ClipTimeMode::clamp);
    check_pose_close(player.pose(), expected);
    player.update(skel, 1.0F);
    CHECK(player.time() == doctest::Approx(clip.duration));
    check_pose_close(player.pose(), expected);
}

TEST_CASE("Anim: AnimationPlayer crossfades clips and interrupts without snapping") {
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip straight = make_static_flex_clip(false);
    const anim::AnimationClip flexed = make_static_flex_clip(true);
    anim::LocalPose straight_pose;
    anim::LocalPose flexed_pose;
    anim::sample_local_pose(skel, straight, 0.0F, straight_pose);
    anim::sample_local_pose(skel, flexed, 0.0F, flexed_pose);

    anim::AnimationPlayer player;
    player.play(straight);
    player.update(skel, 0.0F);
    player.transition_to(flexed, 1.0F, anim::PlaybackMode::once,
                         anim::CrossfadeCurve::linear);
    CHECK(player.transitioning());
    CHECK(player.current_clip() == &flexed);

    anim::LocalPose expected;
    anim::blend_local_poses(straight_pose, flexed_pose, 0.25F, expected);
    check_pose_close(player.update(skel, 0.25F), expected);
    const anim::LocalPose displayed_before_interrupt = player.pose();

    player.transition_to(straight, 0.5F, anim::PlaybackMode::once,
                         anim::CrossfadeCurve::linear);
    check_pose_close(player.update(skel, 0.0F), displayed_before_interrupt);
    anim::blend_local_poses(displayed_before_interrupt, straight_pose, 0.5F, expected);
    check_pose_close(player.update(skel, 0.25F), expected);
    player.update(skel, 0.25F);
    CHECK(!player.transitioning());
    CHECK(!player.finished()); // fade is done; the one-second target clip is not
    player.update(skel, 0.5F);
    CHECK(player.finished());
    check_pose_close(player.pose(), straight_pose);
}

TEST_CASE("Anim: GPU-skinned arm bends to the animated pose" *
          doctest::skip(!vulkan_available())) {
    auto win = platform::Window::create({.title = "vge_anim_test", .width = 320, .height = 240});
    REQUIRE(win.has_value());
    auto exts = platform::Window::required_instance_extensions();
    REQUIRE(exts.has_value());
    auto inst = gpu::Instance::create({.required_extensions = *exts});
    REQUIRE(inst.has_value());
    auto surface = win->create_surface(inst->handle());
    REQUIRE(surface.has_value());
    auto dev = gpu::Device::create(*inst, {.surface = *surface});
    REQUIRE_MESSAGE(dev.has_value(), dev.error().message());
    auto alloc = gpu::Allocator::create(*inst, *dev);
    REQUIRE(alloc.has_value());
    auto sc = gpu::Swapchain::create(*dev, *surface, {.extent = {320, 240}});
    REQUIRE(sc.has_value());
    const VkExtent2D extent = sc->extent();

    auto bindless = render::BindlessTable::create(*dev);
    REQUIRE(bindless.has_value());

    // ---- Arm geometry: 9 rings x 8 verts cylinder, y in [0, 2] ----
    constexpr std::uint32_t rings = 9;
    constexpr std::uint32_t ring_verts = 8;
    constexpr float radius = 0.15F;
    std::vector<float> vertices;    // 8 floats: pos, normal, uv
    std::vector<std::uint32_t> skin; // 8 uints: 4 bone indices + 4 weight bits
    std::vector<std::uint32_t> indices;
    for (std::uint32_t r = 0; r < rings; ++r) {
        const float y = static_cast<float>(r) * 0.25F;
        const float w1 = std::clamp((y - 0.9F) / 0.2F, 0.0F, 1.0F);
        const float w0 = 1.0F - w1;
        for (std::uint32_t s = 0; s < ring_verts; ++s) {
            const float theta = 6.2831853F * static_cast<float>(s) / ring_verts;
            const float cx = std::cos(theta);
            const float sz = std::sin(theta);
            vertices.insert(vertices.end(),
                            {radius * cx, y, radius * sz, cx, 0, sz,
                             static_cast<float>(s) / ring_verts, y * 0.5F});
            const std::uint32_t bones[4] = {0, 1, 0, 0};
            const float weights[4] = {w0, w1, 0, 0};
            for (int k = 0; k < 4; ++k) {
                skin.push_back(bones[k]);
            }
            for (int k = 0; k < 4; ++k) {
                std::uint32_t bits;
                std::memcpy(&bits, &weights[k], 4);
                skin.push_back(bits);
            }
        }
    }
    for (std::uint32_t r = 0; r + 1 < rings; ++r) {
        for (std::uint32_t s = 0; s < ring_verts; ++s) {
            const std::uint32_t a = r * ring_verts + s;
            const std::uint32_t b = r * ring_verts + (s + 1) % ring_verts;
            const std::uint32_t c = a + ring_verts;
            const std::uint32_t d = b + ring_verts;
            indices.insert(indices.end(), {a, c, b, b, c, d});
        }
    }
    const std::uint32_t vertex_count = rings * ring_verts;

    auto make_buf = [&](VkDeviceSize size, bool host, const char* name) {
        auto b = gpu::Buffer::create(*alloc, {.size = size,
                                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              .host_visible = host,
                                              .debug_name = name});
        REQUIRE(b.has_value());
        return std::move(*b);
    };
    auto write_buf = [](gpu::Buffer& buf, const auto& data) {
        REQUIRE(buf.write(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(data.data()), data.size() * sizeof(data[0]))));
    };
    auto bind_vert_buf = make_buf(vertices.size() * 4, true, "bind_verts");
    write_buf(bind_vert_buf, vertices);
    auto skin_attr_buf = make_buf(skin.size() * 4, true, "skin_attrs");
    write_buf(skin_attr_buf, skin);
    auto palette_buf = make_buf(2 * 16 * 4, true, "palette");
    auto out_vert_buf = make_buf(vertices.size() * 4, false, "skinned_verts");
    auto index_buf = make_buf(indices.size() * 4, true, "indices");
    write_buf(index_buf, indices);

    // ---- Camera / light ----
    const math::Matrix4x4 view =
        math::Matrix4x4::look_at_rh({0, 1.0F, 4.0F, 0}, {0, 1.0F, 0, 0}, {0, 1, 0, 0});
    const math::Matrix4x4 proj = math::Matrix4x4::perspective_vulkan(
        1.0472F, static_cast<float>(extent.width) / static_cast<float>(extent.height), 0.1F);
    const math::Matrix4x4 vp = proj * view;

    auto frame_ubo = gpu::Buffer::create(*alloc, {.size = sizeof(FrameUBO),
                                                  .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                                  .host_visible = true,
                                                  .debug_name = "frame_ubo"});
    REQUIRE(frame_ubo.has_value());
    FrameUBO ubo{};
    ubo.view = view;
    ubo.proj = proj;
    ubo.light_dir[1] = -1.0F;
    ubo.light_dir[2] = -0.4F;
    ubo.camera_pos[2] = 4.0F;
    render::extract_frustum_planes(vp, *reinterpret_cast<math::Vector4(*)[6]>(ubo.frustum_planes));
    ubo.inv_view_proj = vp.inverse();
    REQUIRE(frame_ubo->write(
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ubo), sizeof(ubo))));

    auto pool = gpu::CommandPool::create(*dev, dev->info().queues.graphics);
    REQUIRE(pool.has_value());
    auto fence = gpu::Fence::create(*dev);
    REQUIRE(fence.has_value());

    auto one_time_submit = [&](auto&& record) {
        pool->reset();
        auto cmd = pool->allocate();
        REQUIRE(cmd.has_value());
        const VkCommandBufferBeginInfo begin_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        REQUIRE(vkBeginCommandBuffer(*cmd, &begin_ci) == VK_SUCCESS);
        record(*cmd);
        REQUIRE(vkEndCommandBuffer(*cmd) == VK_SUCCESS);
        const VkCommandBufferSubmitInfo cmd_si{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = *cmd};
        const VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                                   .commandBufferInfoCount = 1,
                                   .pCommandBufferInfos = &cmd_si};
        REQUIRE(vkQueueSubmit2(dev->graphics_queue(), 1, &submit, fence->handle()) == VK_SUCCESS);
        REQUIRE(fence->wait(5s));
        fence->reset();
    };

    // White-ish albedo for the arm.
    auto arm_tex = gpu::Image::create(*alloc, {.width = 4, .height = 4,
                                               .format = VK_FORMAT_R8G8B8A8_UNORM,
                                               .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                               .debug_name = "arm_tex"});
    REQUIRE(arm_tex.has_value());
    {
        std::array<std::byte, 4 * 4 * 4> px;
        px.fill(std::byte{210});
        for (std::size_t i = 3; i < px.size(); i += 4) {
            px[i] = std::byte{255};
        }
        auto staging = gpu::Buffer::create(*alloc, {.size = px.size(),
                                                    .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                    .host_visible = true,
                                                    .debug_name = "tex_staging"});
        REQUIRE(staging.has_value());
        REQUIRE(staging->write(px));
        one_time_submit([&](VkCommandBuffer cmd) {
            const VkImageMemoryBarrier2 b0{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .srcAccessMask = VK_ACCESS_2_NONE,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = arm_tex->handle(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep0{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b0};
            vkCmdPipelineBarrier2(cmd, &dep0);
            const VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {4, 4, 1}};
            vkCmdCopyBufferToImage(cmd, staging->handle(), arm_tex->handle(),
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            const VkImageMemoryBarrier2 b1{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = arm_tex->handle(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep1{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b1};
            vkCmdPipelineBarrier2(cmd, &dep1);
        });
    }

    const VkSamplerCreateInfo sampler_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 16.0F};
    VkSampler sampler = VK_NULL_HANDLE;
    REQUIRE(vkCreateSampler(dev->handle(), &sampler_ci, nullptr, &sampler) == VK_SUCCESS);

    // ---- Shaders & pipelines ----
    auto load_module = [&](const char* name) {
        auto spv = gpu::load_spirv(std::string(VGE_SHADER_DIR) + "/" + name);
        REQUIRE_MESSAGE(spv.has_value(), spv.error().message());
        auto mod = gpu::ShaderModule::create(*dev, *spv);
        REQUIRE(mod.has_value());
        return std::move(*mod);
    };
    auto skinning_cs = load_module("skinning.comp.spv");
    auto skinned_vs = load_module("skinned.vert.spv");
    auto gbuffer_fs = load_module("gbuffer.frag.spv");
    auto fullscreen_vs = load_module("fullscreen.vert.spv");
    auto lighting_fs = load_module("lighting.frag.spv");
    auto present_fs = load_module("present.frag.spv");

    const VkPushConstantRange skinning_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(SkinningPush)};
    const VkPushConstantRange skinned_push_range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = sizeof(SkinnedPush)};
    const VkPushConstantRange lighting_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = sizeof(LightingPush)};
    const VkPushConstantRange present_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 4};

    auto skinning_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &skinning_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {skinning_push_range},
               .debug_name = "skinning"});
    REQUIRE_MESSAGE(skinning_pipeline.has_value(), skinning_pipeline.error().message());

    auto skinned_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &skinned_vs, .fragment = &gbuffer_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {skinned_push_range},
               .color_formats = {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                 VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "skinned_gbuffer"});
    REQUIRE_MESSAGE(skinned_pipeline.has_value(), skinned_pipeline.error().message());

    auto lighting_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &lighting_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {lighting_push_range},
               .color_formats = {VK_FORMAT_R8G8B8A8_UNORM},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "lighting"});
    REQUIRE(lighting_pipeline.has_value());

    auto present_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &present_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {present_push_range},
               .color_formats = {sc->format()},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "present"});
    REQUIRE(present_pipeline.has_value());

    // ---- Pose evaluation (CPU) ----
    const anim::Skeleton skel = make_arm_skeleton();
    const anim::AnimationClip clip = make_flex_clip();
    std::array<math::Matrix4x4, 2> pose{};

    auto upload_pose = [&](float time) {
        anim::evaluate_pose(skel, clip, time, pose);
        write_buf(palette_buf, pose);
    };

    // ---- Frame loop: frame 0 bind pose, frame 1 45-degree flex ----
    auto acquire_sem = gpu::Semaphore::create(*dev);
    REQUIRE(acquire_sem.has_value());
    std::vector<gpu::Semaphore> render_sems;
    for (std::uint32_t i = 0; i < sc->image_count(); ++i) {
        auto sem = gpu::Semaphore::create(*dev);
        REQUIRE(sem.has_value());
        render_sems.push_back(std::move(*sem));
    }
    std::vector<bool> image_presented(sc->image_count(), false);

    render::FrameGraph fg;
    std::array<std::vector<std::byte>, 2> snapshots;
    auto readback = gpu::Buffer::create(
        *alloc, {.size = VkDeviceSize{extent.width} * extent.height * 4,
                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 .host_readable = true,
                 .debug_name = "readback"});
    REQUIRE(readback.has_value());

    for (int frame = 0; frame < 2; ++frame) {
        std::uint32_t image_index = 0;
        const VkResult ar =
            vkAcquireNextImageKHR(dev->handle(), sc->handle(), UINT64_MAX,
                                  acquire_sem->handle(), VK_NULL_HANDLE, &image_index);
        REQUIRE((ar == VK_SUCCESS || ar == VK_SUBOPTIMAL_KHR));

        upload_pose(frame == 0 ? 0.0F : 0.5F);

        fg.reset();
        const render::TextureHandle depth = fg.create_texture(
            "depth", {.width = extent.width, .height = extent.height,
                      .format = VK_FORMAT_D32_SFLOAT});
        const render::TextureHandle gb_normal = fg.create_texture(
            "gb_normal", {.width = extent.width, .height = extent.height,
                          .format = VK_FORMAT_A2B10G10R10_UNORM_PACK32});
        const render::TextureHandle gb_albedo = fg.create_texture(
            "gb_albedo", {.width = extent.width, .height = extent.height,
                          .format = VK_FORMAT_R8G8B8A8_UNORM});
        const render::TextureHandle gb_material = fg.create_texture(
            "gb_material", {.width = extent.width, .height = extent.height,
                            .format = VK_FORMAT_R8G8B8A8_UNORM});
        const render::TextureHandle scene_color = fg.create_texture(
            "scene_color", {.width = extent.width, .height = extent.height,
                            .format = VK_FORMAT_R8G8B8A8_UNORM,
                            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        const render::TextureHandle backbuffer = fg.import_texture(
            "backbuffer", sc->image(image_index), sc->image_view(image_index), sc->format(),
            extent, image_presented[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                                 : VK_IMAGE_LAYOUT_UNDEFINED);
        image_presented[image_index] = true;

        // Pass 1: GPU skinning.
        fg.add_compute_pass("skinning", {}, {},
                            [&](const render::PassContext& ctx) {
                                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                  skinning_pipeline->handle());
                                const VkDescriptorSet set = bindless->set();
                                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                        skinning_pipeline->layout(), 0, 1, &set, 0,
                                                        nullptr);
                                const SkinningPush push{.bind_vert_buf = 0,
                                                        .skin_attr_buf = 1,
                                                        .palette_buf = 2,
                                                        .out_vert_buf = 3,
                                                        .vertex_count = vertex_count};
                                vkCmdPushConstants(ctx.cmd, skinning_pipeline->layout(),
                                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                                   &push);
                                vkCmdDispatch(ctx.cmd, (vertex_count + 63) / 64, 1, 1);
                                // skinned verts -> vertex shader read
                                const VkBufferMemoryBarrier2 bb{
                                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                    .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                    .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .buffer = out_vert_buf.handle(), .offset = 0,
                                    .size = VK_WHOLE_SIZE};
                                const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                                           .bufferMemoryBarrierCount = 1,
                                                           .pBufferMemoryBarriers = &bb};
                                vkCmdPipelineBarrier2(ctx.cmd, &dep);
                            });

        // Pass 2: skinned arm into the G-Buffer.
        const std::array gbuffer_atts{
            render::Attachment{.texture = gb_normal, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_albedo, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_material, .clear = {.color = {{0, 0, 0, 0}}}},
        };
        const render::Attachment depth_clear{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass(
            "skinned_gbuffer", {}, gbuffer_atts, depth_clear,
            [&](const render::PassContext& ctx) {
                set_viewport_scissor(ctx.cmd, extent);
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  skinned_pipeline->handle());
                const VkDescriptorSet set = bindless->set();
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        skinned_pipeline->layout(), 0, 1, &set, 0, nullptr);
                SkinnedPush push{};
                const math::Matrix4x4 model = math::Matrix4x4::identity();
                std::memcpy(push.model, model.cols, sizeof(push.model));
                push.texture_index = 0;
                push.vert_buf = 3;
                push.index_buf = 4;
                push.pad0 = 0;
                vkCmdPushConstants(ctx.cmd, skinned_pipeline->layout(),
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(push), &push);
                vkCmdDraw(ctx.cmd, static_cast<std::uint32_t>(indices.size()), 1, 0, 0);
            });

        // Pass 3: lighting.
        const std::array lighting_reads{gb_normal, gb_albedo, gb_material};
        const render::Attachment scene_att{.texture = scene_color,
                                           .clear = {.color = {{0, 0, 0, 0}}}};
        fg.add_graphics_pass(
            "lighting", lighting_reads, {&scene_att, 1}, std::nullopt,
            [&](const render::PassContext& ctx) {
                set_viewport_scissor(ctx.cmd, extent);
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  lighting_pipeline->handle());
                const VkDescriptorSet set = bindless->set();
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        lighting_pipeline->layout(), 0, 1, &set, 0, nullptr);
                const LightingPush push{.splits = {0, 0, 0, 0},
                                        .normal_idx = 1,
                                        .albedo_idx = 2,
                                        .material_idx = 3,
                                        .depth_idx = invalid_index,
                                        .shadow_idx = invalid_index,
                                        .light_buf = 0,
                                        .cluster_buf = invalid_index,
                                        .lights_buf = invalid_index,
                                        .light_count = 0,
                                        .ao_idx = invalid_index};
                vkCmdPushConstants(ctx.cmd, lighting_pipeline->layout(),
                                   VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
                vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
            });

        // Pass 4: present.
        const render::Attachment back_att{.texture = backbuffer,
                                          .clear = {.color = {{0, 0, 0, 1}}}};
        fg.add_graphics_pass(
            "present_blit", {&scene_color, 1}, {&back_att, 1}, std::nullopt,
            [&](const render::PassContext& ctx) {
                set_viewport_scissor(ctx.cmd, extent);
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  present_pipeline->handle());
                const VkDescriptorSet set = bindless->set();
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        present_pipeline->layout(), 0, 1, &set, 0, nullptr);
                const std::uint32_t idx = 4;
                vkCmdPushConstants(ctx.cmd, present_pipeline->layout(),
                                   VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &idx);
                vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
            });
        fg.present(backbuffer);

        REQUIRE(fg.compile(*alloc).has_value());
        bindless->reset_buffers();
        CHECK(bindless->register_buffer(bind_vert_buf.handle(), VK_WHOLE_SIZE) == 0);
        CHECK(bindless->register_buffer(skin_attr_buf.handle(), VK_WHOLE_SIZE) == 1);
        CHECK(bindless->register_buffer(palette_buf.handle(), VK_WHOLE_SIZE) == 2);
        CHECK(bindless->register_buffer(out_vert_buf.handle(), VK_WHOLE_SIZE) == 3);
        CHECK(bindless->register_buffer(index_buf.handle(), VK_WHOLE_SIZE) == 4);
        bindless->reset_textures();
        CHECK(bindless->register_texture(arm_tex->view(), sampler) == 0);
        CHECK(bindless->register_texture(fg.texture_view(gb_normal), sampler) == 1);
        CHECK(bindless->register_texture(fg.texture_view(gb_albedo), sampler) == 2);
        CHECK(bindless->register_texture(fg.texture_view(gb_material), sampler) == 3);
        CHECK(bindless->register_texture(fg.texture_view(scene_color), sampler) == 4);
        bindless->bind_frame_ubo(frame_ubo->handle(), sizeof(FrameUBO));

        pool->reset();
        auto cmd = pool->allocate();
        REQUIRE(cmd.has_value());
        const VkCommandBufferBeginInfo begin_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        REQUIRE(vkBeginCommandBuffer(*cmd, &begin_ci) == VK_SUCCESS);
        fg.execute(*cmd);
        REQUIRE(vkEndCommandBuffer(*cmd) == VK_SUCCESS);

        const VkSemaphoreSubmitInfo wait_si{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = acquire_sem->handle(),
            .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT};
        const VkCommandBufferSubmitInfo cmd_si{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = *cmd};
        const VkSemaphoreSubmitInfo signal_si{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = render_sems[image_index].handle(),
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        const VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                                   .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wait_si,
                                   .commandBufferInfoCount = 1, .pCommandBufferInfos = &cmd_si,
                                   .signalSemaphoreInfoCount = 1,
                                   .pSignalSemaphoreInfos = &signal_si};
        REQUIRE(vkQueueSubmit2(dev->graphics_queue(), 1, &submit, fence->handle()) == VK_SUCCESS);
        REQUIRE(fence->wait(5s));
        fence->reset();

        const VkSwapchainKHR swapchain = sc->handle();
        const VkSemaphore render_done = render_sems[image_index].handle();
        const VkPresentInfoKHR present_info{
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &render_done,
            .swapchainCount = 1, .pSwapchains = &swapchain, .pImageIndices = &image_index};
        const VkResult pr = vkQueuePresentKHR(dev->graphics_queue(), &present_info);
        CHECK((pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR));

        // Snapshot this frame.
        const VkImage scene_img = fg.texture_image(scene_color);
        one_time_submit([&](VkCommandBuffer c) {
            const VkImageMemoryBarrier2 b{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = scene_img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                       .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
            vkCmdPipelineBarrier2(c, &dep);
            const VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {extent.width, extent.height, 1}};
            vkCmdCopyImageToBuffer(c, scene_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback->handle(), 1, &region);
        });
        readback->invalidate();
        const std::byte* data = readback->mapped();
        REQUIRE(data != nullptr);
        snapshots[static_cast<std::size_t>(frame)].assign(data, data + readback->size());
    }

    // ---- Assertions ----
    auto project = [&](float x, float y, float z) {
        const math::Vector4 ndc = vp.transform_point({x, y, z, 1.0F});
        return std::pair{static_cast<std::uint32_t>((ndc.x * 0.5F + 0.5F) *
                                                    static_cast<float>(extent.width)),
                         static_cast<std::uint32_t>((ndc.y * 0.5F + 0.5F) *
                                                    static_cast<float>(extent.height))};
    };
    auto sum_at = [&](std::size_t snap, std::uint32_t x, std::uint32_t y) {
        const std::size_t i = (static_cast<std::size_t>(y) * extent.width + x) * 4;
        const auto& s = snapshots[snap];
        return static_cast<int>(s[i]) + static_cast<int>(s[i + 1]) +
               static_cast<int>(s[i + 2]);
    };

    const auto [sx, sy] = project(0.0F, 1.9F, 0.0F);      // straight arm upper segment
    const auto [bx, by] = project(-0.707F, 1.707F, 0.0F); // 45-degree flexed tip
    MESSAGE("straight pos px: ", sx, ",", sy, " | flexed tip px: ", bx, ",", by);
    REQUIRE(sx < extent.width);
    REQUIRE(sy < extent.height);
    REQUIRE(bx < extent.width);
    REQUIRE(by < extent.height);

    const int straight_bind = sum_at(0, sx, sy);
    const int straight_flex = sum_at(1, sx, sy);
    const int tip_bind = sum_at(0, bx, by);
    const int tip_flex = sum_at(1, bx, by);
    MESSAGE("at straight pos — bind: ", straight_bind, " flexed: ", straight_flex,
            " | at flexed tip — bind: ", tip_bind, " flexed: ", tip_flex);

    CHECK(straight_bind > 60);  // arm present at bind pose
    CHECK(tip_bind < 60);       // nothing there at bind pose (background)
    CHECK(tip_flex > 60);       // the tip moved there when flexed

    // ---- Teardown ----
    vkDeviceWaitIdle(dev->handle());
    fg.reset();
    vkDestroySampler(dev->handle(), sampler, nullptr);
    sc = {};
    vkDestroySurfaceKHR(inst->handle(), *surface, nullptr);
}
