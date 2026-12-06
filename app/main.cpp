// vulcanGE live demo (Phase 4): glTF skinned-character showcase.
// Loads Fox, KayKit Mage and Quatern i us Robot via the fastgltf importer
// (vge::asset), evaluates skeletal animation on the CPU (vge::anim),
// skins on the GPU (compute LBS) and draws through the deferred
// G-Buffer chain next to a meshlet ground plane. Jolt physics
// props (Plan §11) drop onto the ground, stepped at 60 Hz on the
// task graph with interpolated rendering; open the console (`)
// and type 'drop 64' for more. Tab selects a character; 1-6 change
// animation, A toggles autopilot. Close the window or ESC to quit.

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numbers>
#include <print>
#include <vector>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <vge/anim/animation.hpp>
#include <vge/async/task_system.hpp>
#include <vge/core/camera.hpp>
#include <vge/core/clock.hpp>
#include <vge/core/event_bus.hpp>
#include <vge/core/profiler.hpp>
#include <vge/core/scene.hpp>
#include <vge/asset/gltf.hpp>
#include <vge/gpu/gpu.hpp>
#include <vge/math/math.hpp>
#include <vge/physics/physics.hpp>
#include <vge/platform/input.hpp>
#include <vge/platform/window.hpp>
#include <vge/render/bindless_table.hpp>
#include <vge/render/csm.hpp>
#include <vge/ui/ui.hpp>
#include <vge/audio/audio.hpp>
#include <vge/config/config.hpp>
#include <vge/render/frame_graph.hpp>
#include <vge/render/meshlet.hpp>
#include <vge/render/pass_timestamps.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

namespace {

struct FrameUBO {
    math::Matrix4x4 view;
    math::Matrix4x4 proj;
    float light_dir[4];
    float camera_pos[4];
    float frustum_planes[6][4];
    math::Matrix4x4 inv_view_proj;
};

struct MeshletPush {
    float model[16];
    std::uint32_t texture_index;
    std::uint32_t meshlet_count;
    std::uint32_t meshlet_buf;
    std::uint32_t vertex_buf;
    std::uint32_t vidx_buf;
    std::uint32_t tidx_buf;
    std::uint32_t hiz_tex;
    std::uint32_t stats_buf;
    std::uint32_t lod_buf;
    float lod_threshold;
    float lod_px_factor;
};

struct ShadowPush { // shadow.task/mesh caster block (same layout as shadow_tests)
    float model[16];
    std::uint32_t meshlet_count;
    std::uint32_t meshlet_buf;
    std::uint32_t vertex_buf;
    std::uint32_t vidx_buf;
    std::uint32_t tidx_buf;
    std::uint32_t light_buf;
    std::uint32_t cascade_index;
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
constexpr std::uint32_t shadow_atlas_size = 4096;
constexpr std::uint32_t cascade_size = shadow_atlas_size / 2;
constexpr std::size_t light_uints_per_cascade = 40; // light_vp(16) + 6 planes(24)

void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D e) {
    const VkViewport vp{0, 0, static_cast<float>(e.width), static_cast<float>(e.height), 0, 1};
    const VkRect2D sc{{0, 0}, e};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

[[nodiscard]] math::Matrix4x4 trs(const math::Vector4& translation, float yaw_rad, float scale) {
    math::Matrix4x4 m =
        math::Quaternion::from_axis_angle({0, 1, 0, 0}, yaw_rad).to_matrix();
    for (std::size_t c = 0; c < 3; ++c) {
        m.cols[c].x *= scale;
        m.cols[c].y *= scale;
        m.cols[c].z *= scale;
    }
    m.cols[3] = {translation.x, translation.y, translation.z, 1.0F};
    return m;
}

enum class CharacterKind : std::uint8_t { fox, mage, robot };
enum class ManualContinuation : std::uint8_t { none, idle, sit_idle };

struct DemoStep {
    const char* clip = "";
    anim::PlaybackMode mode = anim::PlaybackMode::loop;
    float hold_s = 0.0F; // loop: total duration; once: dwell after completion
    float fade_s = 0.4F;
};

// A loaded glTF character with its GPU skinning and animation resources.
struct Character {
    asset::SkinnedScene scene;
    gpu::Buffer bind_vert_buf;
    gpu::Buffer skin_attr_buf;
    gpu::Buffer palette_buf;
    gpu::Buffer out_vert_buf;
    gpu::Buffer index_buf;
    anim::AnimationPlayer player;
    std::vector<math::Matrix4x4> pose;                     // GPU skinning palette
    math::Matrix4x4 model = math::Matrix4x4::identity(); // initial local
    core::NodeId node = core::invalid_node;              // scene graph node
    std::uint32_t vertex_count = 0;
    std::uint32_t index_count = 0;
    // Bindless indices, refreshed every frame at registration time.
    std::uint32_t i_bind = 0, i_skin = 0, i_palette = 0, i_out = 0, i_index = 0;
    std::uint32_t tex_index = 0;
    const char* name = "";
    CharacterKind kind = CharacterKind::fox;

    std::vector<DemoStep> steps;
    std::size_t step_index = 0;
    float step_elapsed = 0.0F;
    bool auto_play = true;
    bool seated = false;
    ManualContinuation manual_after = ManualContinuation::none;
};

[[nodiscard]] const char* idle_clip(const Character& c) {
    switch (c.kind) {
    case CharacterKind::fox:
        return "Survey";
    case CharacterKind::mage:
        return "Idle";
    case CharacterKind::robot:
        return "Robot_Idle";
    }
    std::unreachable();
}

bool transition_clip(Character& c, const char* name, anim::PlaybackMode mode, float fade_s) {
    const anim::AnimationClip* clip = c.scene.find_clip(name);
    if (clip == nullptr) return false;
    (void)c.scene.select_clip(clip->name);
    c.player.transition_to(*clip, fade_s, mode);
    return true;
}

void start_demo_step(Character& c) {
    if (c.steps.empty()) return;
    c.step_index %= c.steps.size();
    const DemoStep& step = c.steps[c.step_index];
    (void)transition_clip(c, step.clip, step.mode, step.fade_s);
    c.step_elapsed = 0.0F;
    c.manual_after = ManualContinuation::none;
}

void set_demo_steps(Character& c, std::initializer_list<DemoStep> steps) {
    c.steps = steps;
    c.step_index = 0;
    c.auto_play = true;
    start_demo_step(c);
}

void manual_action(Character& c, int action) {
    if (action < 1 || action > 6) return;
    c.auto_play = false;
    c.manual_after = ManualContinuation::none;
    if (action != 4) c.seated = false;

    const char* clip = idle_clip(c);
    anim::PlaybackMode mode = anim::PlaybackMode::loop;
    ManualContinuation after = ManualContinuation::none;
    if (action == 2) {
        clip = c.kind == CharacterKind::fox ? "Walk"
               : c.kind == CharacterKind::mage ? "Walking_A"
                                               : "Robot_Walking";
    } else if (action == 3) {
        clip = c.kind == CharacterKind::fox ? "Run"
               : c.kind == CharacterKind::mage ? "Running_A"
                                               : "Robot_Running";
    } else if (action == 4) {
        if (c.kind == CharacterKind::mage) {
            clip = c.seated ? "Sit_Floor_StandUp" : "Sit_Floor_Down";
            mode = anim::PlaybackMode::once;
            after = c.seated ? ManualContinuation::idle : ManualContinuation::sit_idle;
            c.seated = !c.seated;
        } else if (c.kind == CharacterKind::robot) {
            clip = c.seated ? "Robot_Standing" : "Robot_Sitting";
            mode = anim::PlaybackMode::once;
            after = c.seated ? ManualContinuation::idle : ManualContinuation::none;
            c.seated = !c.seated;
        }
        // Fox has no sit clip: 4 selects its Survey/look-around animation.
    } else if (action == 5) {
        clip = c.kind == CharacterKind::fox ? "Survey"
               : c.kind == CharacterKind::mage ? "Cheer"
                                               : "Robot_Dance";
        if (c.kind == CharacterKind::mage) {
            mode = anim::PlaybackMode::once;
            after = ManualContinuation::idle;
        }
    } else if (action == 6) {
        clip = c.kind == CharacterKind::fox ? "Survey"
               : c.kind == CharacterKind::mage ? "Hit_A"
                                               : "Robot_Wave";
        if (c.kind != CharacterKind::fox) {
            mode = anim::PlaybackMode::once;
            after = ManualContinuation::idle;
        }
    }
    c.manual_after = after;
    (void)transition_clip(c, clip, mode, 0.35F);
}

void update_character(Character& c, float dt_s) {
    if (c.auto_play && !c.steps.empty()) {
        const DemoStep& step = c.steps[c.step_index];
        bool advance = false;
        if (step.mode == anim::PlaybackMode::loop) {
            c.step_elapsed += dt_s;
            advance = c.step_elapsed >= step.hold_s;
        } else if (c.player.finished()) {
            c.step_elapsed += dt_s;
            advance = c.step_elapsed >= step.hold_s;
        }
        if (advance) {
            c.step_index = (c.step_index + 1) % c.steps.size();
            start_demo_step(c);
        }
    } else if (!c.auto_play && c.manual_after != ManualContinuation::none &&
               c.player.finished()) {
        const ManualContinuation after = c.manual_after;
        c.manual_after = ManualContinuation::none;
        if (after == ManualContinuation::sit_idle) {
            (void)transition_clip(c, "Sit_Floor_Idle", anim::PlaybackMode::loop, 0.2F);
        } else {
            (void)transition_clip(c, idle_clip(c), anim::PlaybackMode::loop, 0.25F);
        }
    }
    (void)c.player.update(c.scene.skeleton, dt_s);
}

} // namespace

int main() {
    auto win = platform::Window::create({.title = "vulcanGE demo — Phase 4 glTF showcase (ESC)",
                                         .width = 1280, .height = 720});
    if (!win) {
        std::println(stderr, "window creation failed");
        return 1;
    }
    auto exts = platform::Window::required_instance_extensions();
    if (!exts) return 1;
    auto inst = gpu::Instance::create({.required_extensions = *exts});
    if (!inst) return 1;
    auto surface = win->create_surface(inst->handle());
    if (!surface) return 1;
    auto dev = gpu::Device::create(*inst, {.surface = *surface});
    if (!dev) {
        std::println(stderr, "device creation failed: {}", dev.error().message());
        return 1;
    }
    if (!dev->info().features.mesh_shader) {
        std::println(stderr, "demo requires VK_EXT_mesh_shader");
        return 1;
    }
    auto alloc = gpu::Allocator::create(*inst, *dev);
    if (!alloc) return 1;

    const VkImageUsageFlags sc_extra = VK_IMAGE_USAGE_TRANSFER_SRC_BIT; // screenshot hooks
    VkExtent2D extent = win->framebuffer_extent();
    auto sc = gpu::Swapchain::create(*dev, *surface, {.extent = extent, .extra_usage = sc_extra});
    if (!sc) return 1;
    extent = sc->extent();
    std::println("swapchain {}x{}, {} images", extent.width, extent.height, sc->image_count());

    auto bindless = render::BindlessTable::create(*dev);
    if (!bindless) return 1;

    const auto draw_mesh_tasks = reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(
        vkGetDeviceProcAddr(dev->handle(), "vkCmdDrawMeshTasksEXT"));
    if (draw_mesh_tasks == nullptr) return 1;

    auto make_buf = [&](VkDeviceSize size, bool host, const char* name) {
        auto b = gpu::Buffer::create(*alloc, {.size = size,
                                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              .host_visible = host,
                                              .debug_name = name});
        if (!b) {
            std::println(stderr, "buffer {} allocation failed", name);
            std::exit(1);
        }
        return std::move(*b);
    };
    auto write_buf = [](gpu::Buffer& buf, const auto& data) {
        (void)buf.write(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(data.data()), data.size() * sizeof(data[0])));
    };

    // ---- Characters (glTF skinned meshes) ----
    auto load_character = [&](const char* file, const char* initial_clip,
                              const math::Matrix4x4& placement, const char* name,
                              CharacterKind kind,
                              std::span<const std::string_view> excluded_rigid_nodes = {}) {
        Character c;
        auto scene = asset::load_gltf_skinned(std::string(VGE_ASSET_DIR) + "/" + file, 0,
                                              excluded_rigid_nodes);
        if (!scene) {
            std::println(stderr, "{}: {}", name, scene.error());
            std::exit(1);
        }
        c.scene = std::move(*scene);
        if (!c.scene.select_clip(initial_clip)) {
            std::println(stderr, "{}: missing initial clip {}", name, initial_clip);
            std::exit(1);
        }
        c.name = name;
        c.kind = kind;
        c.vertex_count = static_cast<std::uint32_t>(c.scene.mesh.vertices.size() / 8);
        c.index_count = static_cast<std::uint32_t>(c.scene.mesh.indices.size());
        c.model = placement * c.scene.root_transform;
        const std::size_t bones = c.scene.skeleton.parents.size();
        c.pose.resize(bones);
        c.bind_vert_buf = make_buf(c.scene.mesh.vertices.size() * 4, true, "bind_verts");
        write_buf(c.bind_vert_buf, c.scene.mesh.vertices);
        c.skin_attr_buf = make_buf(c.scene.mesh.skin.size() * 4, true, "skin_attrs");
        write_buf(c.skin_attr_buf, c.scene.mesh.skin);
        c.palette_buf = make_buf(bones * sizeof(math::Matrix4x4), true, "palette");
        c.out_vert_buf = make_buf(c.scene.mesh.vertices.size() * 4, false, "skinned_verts");
        c.index_buf = make_buf(c.scene.mesh.indices.size() * 4, true, "indices");
        write_buf(c.index_buf, c.scene.mesh.indices);
        const auto* active_clip = c.scene.active_clip();
        c.player.play(*active_clip);
        std::println("{}: {} verts, {} tris, {} bones, {} clips, active {} ({:.2f}s)", name,
                     c.vertex_count, c.index_count / 3, bones, c.scene.clips.size(),
                     active_clip != nullptr ? active_clip->name : "<none>",
                     active_clip != nullptr ? active_clip->duration : 0.0F);
        return c;
    };

    std::vector<Character> characters;
    core::SceneGraph scene; // §4.2 flat hierarchy: ground/chars/balls
    // Fox is authored ~100x real size with no scale node; shrink + lay along X.
    characters.push_back(load_character("Fox/Fox.glb", "Survey",
                                        trs({-2.6F, 0.0F, 0.0F, 0}, 1.35F, 0.022F),
                                        "Fox", CharacterKind::fox));
    // The CC0 pack includes alternate books and one/two-handed weapons at the
    // same attachment points. Keep the hat, cape and one-handed wand visible.
    constexpr std::string_view mage_excluded_attachments[] = {"Spellbook", "Spellbook_open",
                                                               "2H_Staff"};
    characters.push_back(load_character("KayKit/Mage.glb", "Idle",
                                        trs({-0.2F, 0.0F, 0.4F, 0}, 0.15F, 0.9F),
                                        "Mage", CharacterKind::mage, mage_excluded_attachments));
    characters.push_back(load_character("Quaternius/Robot.glb", "Robot_Idle",
                                        trs({2.3F, 0.0F, 0.1F, 0}, -0.5F, 0.5F),
                                        "Robot", CharacterKind::robot));

    set_demo_steps(characters[0], {
        {"Survey", anim::PlaybackMode::loop, 3.0F, 0.6F},
        {"Walk", anim::PlaybackMode::loop, 4.0F, 0.35F},
        {"Run", anim::PlaybackMode::loop, 3.0F, 0.3F},
        {"Walk", anim::PlaybackMode::loop, 3.0F, 0.35F},
    });
    set_demo_steps(characters[1], {
        {"Idle", anim::PlaybackMode::loop, 3.0F, 0.5F},
        {"Walking_A", anim::PlaybackMode::loop, 4.0F, 0.4F},
        {"Running_A", anim::PlaybackMode::loop, 3.0F, 0.3F},
        {"Walking_A", anim::PlaybackMode::loop, 2.0F, 0.35F},
        {"Sit_Floor_Down", anim::PlaybackMode::once, 0.2F, 0.3F},
        {"Sit_Floor_Idle", anim::PlaybackMode::loop, 3.0F, 0.25F},
        {"Sit_Floor_StandUp", anim::PlaybackMode::once, 0.1F, 0.3F},
        {"Cheer", anim::PlaybackMode::once, 0.2F, 0.35F},
    });
    set_demo_steps(characters[2], {
        {"Robot_Idle", anim::PlaybackMode::loop, 3.0F, 0.5F},
        {"Robot_Walking", anim::PlaybackMode::loop, 3.0F, 0.35F},
        {"Robot_Running", anim::PlaybackMode::loop, 3.0F, 0.3F},
        {"Robot_Dance", anim::PlaybackMode::loop, 4.0F, 0.4F},
        {"Robot_Sitting", anim::PlaybackMode::once, 2.0F, 0.25F},
        {"Robot_Standing", anim::PlaybackMode::once, 0.1F, 0.25F},
        {"Robot_Wave", anim::PlaybackMode::once, 0.2F, 0.3F},
    });
    for (auto& c : characters) {
        (void)c.player.update(c.scene.skeleton, 0.0F); // initialize before a zero-tick frame
        c.node = scene.create_node(core::invalid_node, c.model);
    }

    // ---- Spatial audio (Plan §14): optional; silent when no device ----
    std::optional<audio::Engine> audio_eng;
    if (auto eng = audio::Engine::create({}); eng.has_value()) {
        audio_eng.emplace(std::move(*eng));
    } else {
        std::println(stderr, "audio unavailable ({}); continuing silent", eng.error().message);
    }
    const auto hum_clip = audio::Clip::sine(180.0F, 2.0F); // robot hum
    const auto pad_clip = audio::Clip::sine(70.0F, 3.0F);  // ambience bed
    std::optional<audio::Voice> hum_voice;
    std::optional<audio::Voice> pad_voice;
    if (audio_eng) {
        if (auto v = audio_eng->play(hum_clip,
                                     {.position = {.x = 2.3F, .y = 1.0F, .z = 0.1F},
                                      .bus = audio::Bus::sfx, .looping = true, .gain = 0.10F});
            v.has_value()) {
            hum_voice.emplace(std::move(*v));
        }
        if (auto v = audio_eng->play(pad_clip,
                                     {.bus = audio::Bus::music, .looping = true,
                                      .spatial = false, .gain = 0.05F});
            v.has_value()) {
            pad_voice.emplace(std::move(*v));
        }
        std::println("audio: {} Hz x{} ch", audio_eng->sample_rate(), audio_eng->channels());
    }

    // ---- Ground plane (meshlet path) ----
    const float h = 15.0F;
    const std::vector<float> ground_verts = {
        -h, 0, -h, 0, 1, 0, 0, 0, h,  0, -h, 0, 1, 0, 1, 0,
        h,  0, h,  0, 1, 0, 1, 1, -h, 0, h,  0, 1, 0, 0, 1,
    };
    const std::vector<std::uint32_t> ground_idx = {0, 2, 1, 0, 3, 2};
    auto mesh_ground =
        render::MeshletSet::create(*alloc, ground_verts, ground_idx, "ground");
    if (!mesh_ground) return 1;

    // Unit UV-sphere (pos3 normal3 uv2, radius 1) shared by all physics balls;
    // the per-ball model matrix scales it to ball_radius.
    std::vector<float> ball_verts;
    std::vector<std::uint32_t> ball_idx;
    {
        constexpr int seg = 16, rings = 8;
        constexpr float pi = std::numbers::pi_v<float>;
        for (int r = 0; r <= rings; ++r) {
            const float theta = pi * static_cast<float>(r) / static_cast<float>(rings);
            const float st = std::sin(theta), ct = std::cos(theta);
            for (int s = 0; s <= seg; ++s) {
                const float phi = 2.0F * pi * static_cast<float>(s) / static_cast<float>(seg);
                const float x = st * std::cos(phi), z = st * std::sin(phi);
                ball_verts.insert(ball_verts.end(),
                                  {x, ct, z, x, ct, z,
                                   static_cast<float>(s) / static_cast<float>(seg),
                                   static_cast<float>(r) / static_cast<float>(rings)});
            }
        }
        for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < seg; ++s) {
                const auto a = static_cast<std::uint32_t>(r * (seg + 1) + s);
                const auto b = a + static_cast<std::uint32_t>(seg + 1);
                ball_idx.insert(ball_idx.end(), {a, b, a + 1, a + 1, b, b + 1});
            }
        }
    }
    auto mesh_ball =
        render::MeshletSet::create(*alloc, ball_verts, ball_idx, "ball_sphere");
    if (!mesh_ball) return 1;

    // ---- Physics props (Plan §11): Jolt world stepped on the task graph ----
    async::TaskSystem task_pool;
    auto phys_world = physics::PhysicsWorld::create(task_pool);
    if (!phys_world) {
        std::println(stderr, "physics init failed: {}", phys_world.error());
        return 1;
    }
    // Static floor matching the render ground plane (top at y = 0).
    (void)phys_world->add_static_box({h, 1.0F, h, 0.0F}, {0.0F, -1.0F, 0.0F, 1.0F});

    const core::NodeId ground_node = scene.create_node(); // identity
    constexpr float ball_radius = 0.30F;
    constexpr std::size_t max_balls = 512;
    std::vector<physics::BodyHandle> balls;
    std::vector<core::NodeId> ball_nodes;
    auto drop_balls = [&](int n) {
        const std::size_t base = balls.size();
        for (int i = 0; i < n && balls.size() < max_balls; ++i) {
            const std::size_t k = base + static_cast<std::size_t>(i);
            const float gx = static_cast<float>(k % 4) - 1.5F;
            const float gz = static_cast<float>((k / 4) % 4) - 1.5F;
            const float gy =
                2.0F + static_cast<float>(k / 16) * (2.0F * ball_radius + 0.05F);
            balls.push_back(phys_world->add_dynamic_sphere(
                ball_radius,
                {gx * (2.2F * ball_radius), gy, -3.2F + gz * (2.2F * ball_radius), 1.0F}));
            ball_nodes.push_back(scene.create_node());
        }
    };
    drop_balls(32); // an initial pile so physics load is visible from frame 0

    // ---- Per-frame resources ----
    auto light_buf = gpu::Buffer::create(
        *alloc, {.size = render::max_shadow_cascades * light_uints_per_cascade * 4,
                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 .host_visible = true, .debug_name = "csm_cascades"});
    if (!light_buf) return 1;
    auto frame_ubo = gpu::Buffer::create(*alloc, {.size = sizeof(FrameUBO),
                                                  .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                                  .host_visible = true,
                                                  .debug_name = "frame_ubo"});
    if (!frame_ubo) return 1;

    // ---- Textures ----
    auto pool = gpu::CommandPool::create(*dev, dev->info().queues.graphics);
    if (!pool) return 1;
    auto fence = gpu::Fence::create(*dev);
    if (!fence) return 1;

    auto one_time_submit = [&](auto&& record) {
        pool->reset();
        auto cmd = pool->allocate();
        const VkCommandBufferBeginInfo begin_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vkBeginCommandBuffer(*cmd, &begin_ci);
        record(*cmd);
        vkEndCommandBuffer(*cmd);
        const VkCommandBufferSubmitInfo cmd_si{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = *cmd};
        const VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                                   .commandBufferInfoCount = 1,
                                   .pCommandBufferInfos = &cmd_si};
        vkQueueSubmit2(dev->graphics_queue(), 1, &submit, fence->handle());
        (void)fence->wait(5s);
        fence->reset();
    };

    auto capture_screenshot = [&](gpu::Allocator& al, VkImage image, VkFormat fmt,
                                  VkExtent2D ext, const char* path) {
        const VkDeviceSize size = VkDeviceSize{ext.width} * ext.height * 4;
        auto rb = gpu::Buffer::create(al, {.size = size,
                                           .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           .host_readable = true,
                                           .debug_name = "shot_readback"});
        if (!rb) return;
        one_time_submit([&](VkCommandBuffer cmd) {
            const VkImageMemoryBarrier2 b0{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep0{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b0};
            vkCmdPipelineBarrier2(cmd, &dep0);
            const VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {ext.width, ext.height, 1}};
            vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb->handle(), 1, &region);
            const VkImageMemoryBarrier2 b1{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .dstAccessMask = VK_ACCESS_2_NONE,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep1{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b1};
            vkCmdPipelineBarrier2(cmd, &dep1);
        });
        rb->invalidate();
        const std::byte* bytes = rb->mapped();
        if (bytes == nullptr) return;
        FILE* f = std::fopen(path, "wb");
        if (f == nullptr) return;
        std::fprintf(f, "P6\n%u %u\n255\n", ext.width, ext.height);
        const bool bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
        for (std::uint32_t y = 0; y < ext.height; ++y) {
            for (std::uint32_t x = 0; x < ext.width; ++x) {
                const std::byte* px = bytes + (y * ext.width + x) * 4;
                const std::byte rgb[3] = {bgra ? px[2] : px[0], px[1], bgra ? px[0] : px[2]};
                (void)std::fwrite(rgb, 1, 3, f);
            }
        }
        std::fclose(f);
        std::println("screenshot written to {}", path);
    };

    auto upload_rgba8 = [&](std::uint32_t w, std::uint32_t h, std::span<const std::byte> px,
                            const char* name) {
        auto img = gpu::Image::create(*alloc, {.width = w, .height = h,
                                               .format = VK_FORMAT_R8G8B8A8_UNORM,
                                               .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                               .debug_name = name});
        auto staging = gpu::Buffer::create(*alloc, {.size = px.size(),
                                                    .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                    .host_visible = true,
                                                    .debug_name = "tex_staging"});
        (void)staging->write(px);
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
                .image = img->handle(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep0{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b0};
            vkCmdPipelineBarrier2(cmd, &dep0);
            const VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {w, h, 1}};
            vkCmdCopyBufferToImage(cmd, staging->handle(), img->handle(),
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
                .image = img->handle(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep1{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b1};
            vkCmdPipelineBarrier2(cmd, &dep1);
        });
        return std::move(*img);
    };

    auto solid_texture = [&](std::uint8_t r, std::uint8_t g, std::uint8_t b, const char* name) {
        std::vector<std::byte> px(4 * 4 * 4);
        for (std::size_t i = 0; i < 16; ++i) {
            px[i * 4 + 0] = std::byte{r};
            px[i * 4 + 1] = std::byte{g};
            px[i * 4 + 2] = std::byte{b};
            px[i * 4 + 3] = std::byte{255};
        }
        return upload_rgba8(4, 4, px, name);
    };

    auto ground_tex = solid_texture(96, 128, 82, "ground_green");
    auto fox_tex = solid_texture(206, 120, 52, "fox_orange");
    auto mage_tex = solid_texture(116, 82, 180, "mage_purple");
    auto robot_tex = solid_texture(205, 112, 48, "robot_orange");
    auto ball_tex = solid_texture(196, 64, 64, "ball_red");

    // ---- HUD: MSDF font atlas + dynamic quad batch (Plan §15) ----
    auto atlas_result = ui::build_font_atlas("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf");
    const bool hud_enabled = atlas_result.has_value();
    if (!hud_enabled) {
        std::println(stderr, "HUD disabled: font atlas failed: {}", atlas_result.error());
    }
    std::optional<gpu::Image> atlas_tex;
    if (hud_enabled) {
        auto img = upload_rgba8(atlas_result->width, atlas_result->height,
                                atlas_result->pixels, "msdf_atlas");
        atlas_tex.emplace(std::move(img));
    }
    constexpr std::size_t hud_max_quads = 512;
    auto hud_quad_buf = gpu::Buffer::create(
        *alloc, {.size = hud_max_quads * 12 * sizeof(float),
                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 .host_visible = true, .debug_name = "hud_quads"});
    if (!hud_quad_buf) {
        std::println(stderr, "HUD quad buffer failed");
        return 1;
    }
    std::vector<ui::UiQuad> hud_quads;

    const VkSamplerCreateInfo sampler_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 16.0F};
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(dev->handle(), &sampler_ci, nullptr, &sampler);

    // ---- Shaders & pipelines ----
    auto load_module = [&](const char* name) {
        auto spv = gpu::load_spirv(std::string(VGE_SHADER_DIR) + "/" + name);
        if (!spv) {
            std::println(stderr, "shader {} missing: {}", name, spv.error().message());
            std::exit(1);
        }
        auto mod = gpu::ShaderModule::create(*dev, *spv);
        if (!mod) std::exit(1);
        return std::move(*mod);
    };
    auto task_shader = load_module("meshlet.task.spv");
    auto mesh_shader = load_module("meshlet.mesh.spv");
    auto skinning_cs = load_module("skinning.comp.spv");
    auto skinned_vs = load_module("skinned.vert.spv");
    auto gbuffer_fs = load_module("gbuffer.frag.spv");
    auto fullscreen_vs = load_module("fullscreen.vert.spv");
    auto lighting_fs = load_module("lighting.frag.spv");
    auto present_fs = load_module("present.frag.spv");
    auto shadow_task = load_module("shadow.task.spv");
    auto shadow_mesh = load_module("shadow.mesh.spv");
    auto ui_vs = load_module("ui.vert.spv");
    auto ui_fs = load_module("ui_msdf.frag.spv");

    const VkPushConstantRange meshlet_push_range{
        .stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT |
                      VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = sizeof(MeshletPush)};
    const VkPushConstantRange shadow_push_range{
        .stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
        .offset = 0, .size = sizeof(ShadowPush)};
    const VkPushConstantRange skinning_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(SkinningPush)};
    const VkPushConstantRange skinned_push_range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = sizeof(SkinnedPush)};
    const VkPushConstantRange lighting_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = sizeof(LightingPush)};
    const VkPushConstantRange present_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 4};
    const VkPushConstantRange ui_push_range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = 16};

    auto shadow_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &shadow_task, .mesh = &shadow_mesh,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {shadow_push_range},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "csm_casters"});
    auto skinning_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &skinning_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {skinning_push_range},
               .debug_name = "skinning"});
    auto prepass_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &task_shader, .mesh = &mesh_shader,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {meshlet_push_range},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "meshlet_prepass"});
    auto skinned_prepass_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &skinned_vs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {skinned_push_range},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "skinned_prepass"});
    auto gbuffer_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &task_shader, .mesh = &mesh_shader, .fragment = &gbuffer_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {meshlet_push_range},
               .color_formats = {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                 VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = false,
               .depth_compare = VK_COMPARE_OP_EQUAL,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "meshlet_gbuffer"});
    auto skinned_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &skinned_vs, .fragment = &gbuffer_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {skinned_push_range},
               .color_formats = {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                 VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = false,
               .depth_compare = VK_COMPARE_OP_EQUAL,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "skinned_gbuffer"});
    auto lighting_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &lighting_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {lighting_push_range},
               .color_formats = {VK_FORMAT_R8G8B8A8_UNORM},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "lighting"});
    auto present_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &present_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {present_push_range},
               .color_formats = {sc->format()},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "present"});
    auto ui_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &ui_vs, .fragment = &ui_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {ui_push_range},
               .color_formats = {sc->format()},
               .cull_mode = VK_CULL_MODE_NONE,
               .blend = gpu::BlendMode::alpha,
               .debug_name = "hud_ui"});
    if (!shadow_pipeline || !skinning_pipeline || !prepass_pipeline || !skinned_prepass_pipeline ||
        !gbuffer_pipeline || !skinned_pipeline ||
        !lighting_pipeline || !present_pipeline || !ui_pipeline) {
        std::println(stderr, "pipeline creation failed");
        return 1;
    }

    // ---- Frame sync ----
    auto acquire_sem = gpu::Semaphore::create(*dev);
    std::vector<gpu::Semaphore> render_sems;
    for (std::uint32_t i = 0; i < sc->image_count(); ++i) {
        auto sem = gpu::Semaphore::create(*dev);
        render_sems.push_back(std::move(*sem));
    }
    std::vector<bool> image_presented(sc->image_count(), false);

    const math::Vector4 light_dir = math::Vector4{0.30F, -1.0F, -0.35F, 0}.normalized3();
    render::FrameGraph fg;

    // ---- Profiling (§16.1): CPU zones + per-pass GPU timestamps ----
    core::Profiler cpu_prof;
    auto pass_ts = render::PassTimestamps::create(*dev, 32);
    if (pass_ts) {
        fg.set_timestamps(&*pass_ts);
    } else {
        std::println(stderr, "GPU pass timing unavailable; HUD shows CPU zones only");
    }

    LightingPush lighting_push{};
    std::uint32_t hud_quad_buf_idx = 0;
    std::uint32_t light_buf_idx = 0;
    std::uint32_t hud_atlas_idx = 0;
    std::uint32_t ground_tex_index = 0;
    std::uint32_t ball_tex_index = 0;
    std::uint32_t scene_tex_index = 0;
    std::uint32_t scene_updated = 0; // nodes recomputed by update_world()

    auto draw_ground = [&](const render::PassContext& ctx, const gpu::GraphicsPipeline& pipe,
                           std::uint32_t buf_base) {
        MeshletPush push{};
        std::memcpy(push.model, scene.world(ground_node).cols, sizeof(push.model));
        push.texture_index = ground_tex_index;
        push.meshlet_count = mesh_ground->meshlet_count();
        push.meshlet_buf = buf_base + 0;
        push.vertex_buf = buf_base + 1;
        push.vidx_buf = buf_base + 2;
        push.tidx_buf = buf_base + 3;
        push.hiz_tex = invalid_index;
        push.stats_buf = invalid_index;
        push.lod_buf = invalid_index;
        push.lod_threshold = 0.0F;
        push.lod_px_factor = 0.0F;
        vkCmdPushConstants(ctx.cmd, pipe.layout(),
                           VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT |
                               VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(push), &push);
        draw_mesh_tasks(ctx.cmd, (mesh_ground->meshlet_count() + 31) / 32, 1, 1);
    };

    // Physics balls: one meshlet draw per ball, model = interpolated physics
    // transform (ball_models is refreshed per frame before pass recording).
    auto draw_balls = [&](const render::PassContext& ctx, const gpu::GraphicsPipeline& pipe,
                          std::uint32_t buf_base) {
        MeshletPush push{};
        push.texture_index = ball_tex_index;
        push.meshlet_count = mesh_ball->meshlet_count();
        push.meshlet_buf = buf_base + 0;
        push.vertex_buf = buf_base + 1;
        push.vidx_buf = buf_base + 2;
        push.tidx_buf = buf_base + 3;
        push.hiz_tex = invalid_index;
        push.stats_buf = invalid_index;
        push.lod_buf = invalid_index;
        push.lod_threshold = 0.0F;
        push.lod_px_factor = 0.0F;
        const auto groups = (mesh_ball->meshlet_count() + 31) / 32;
        for (const core::NodeId n : ball_nodes) {
            std::memcpy(push.model, scene.world(n).cols, sizeof(push.model));
            vkCmdPushConstants(ctx.cmd, pipe.layout(),
                               VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT |
                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(push), &push);
            draw_mesh_tasks(ctx.cmd, groups, 1, 1);
        }
    };

    // CSM caster draw: one meshlet draw per cascade quadrant (§6.1).
    auto draw_caster = [&](const render::PassContext& ctx, const render::MeshletSet& mesh,
                           const math::Matrix4x4& mdl, std::uint32_t buf_base,
                           std::uint32_t light_idx, std::uint32_t cascade) {
        ShadowPush push{};
        std::memcpy(push.model, mdl.cols, sizeof(push.model));
        push.meshlet_count = mesh.meshlet_count();
        push.meshlet_buf = buf_base + 0;
        push.vertex_buf = buf_base + 1;
        push.vidx_buf = buf_base + 2;
        push.tidx_buf = buf_base + 3;
        push.light_buf = light_idx;
        push.cascade_index = cascade;
        vkCmdPushConstants(ctx.cmd, shadow_pipeline->layout(),
                           VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                           sizeof(push), &push);
        draw_mesh_tasks(ctx.cmd, (mesh.meshlet_count() + 31) / 32, 1, 1);
    };

    auto draw_character = [&](const render::PassContext& ctx, const gpu::GraphicsPipeline& pipe,
                              const Character& c) {
        SkinnedPush push{};
        std::memcpy(push.model, scene.world(c.node).cols, sizeof(push.model));
        push.texture_index = c.tex_index;
        push.vert_buf = c.i_out;
        push.index_buf = c.i_index;
        vkCmdPushConstants(ctx.cmd, pipe.layout(),
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(push), &push);
        vkCmdDraw(ctx.cmd, c.index_count, 1, 0, 0);
    };

    // Screenshot config (debug hook): copies the presented backbuffer to a PPM.
    int shot_frame = [] {
        const char* e = std::getenv("VGE_SHOT_FRAME");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    const char* shot_path = [] {
        const char* e = std::getenv("VGE_SHOT_PATH");
        return e != nullptr ? e : "/tmp/vge_shot.ppm";
    }();
    const int kick_frame = [] { // test hook: auto-kick at frame N
        const char* e = std::getenv("VGE_KICK_FRAME");
        return e != nullptr ? std::atoi(e) : 0;
    }();

    // ---- Dev console overlay (Plan §17.5 on the §15.2 MSDF HUD) ----
    config::CvarRegistry cvars;
    (void)cvars.register_float("cam_radius", 5.6, "orbit camera radius (m)",
                               config::CvarFlag::archive, 1.5, 25.0);
    (void)cvars.register_float("anim_speed", 1.0, "global animation timescale",
                               config::CvarFlag::archive, 0.0, 4.0);
    config::Console console(cvars);
    bool console_open = std::getenv("VGE_CONSOLE_DEMO") != nullptr; // screenshot test hook
    std::string console_input;
    std::string shot_request; // queued by the console 'screenshot' command

    struct ConsoleInputState {
        bool* open;
        std::string* input;
        config::Console* console;
    };
    ConsoleInputState cis{&console_open, &console_input, &console};
    glfwSetWindowUserPointer(win->handle(), &cis);
    glfwSetCharCallback(win->handle(), [](GLFWwindow* w, unsigned int cp) {
        const auto* s = static_cast<ConsoleInputState*>(glfwGetWindowUserPointer(w));
        if (!*s->open) return;
        if (cp >= 32 && cp <= 126) s->input->push_back(static_cast<char>(cp));
    });
    glfwSetKeyCallback(win->handle(), [](GLFWwindow* w, int key, int, int action, int) {
        auto* s = static_cast<ConsoleInputState*>(glfwGetWindowUserPointer(w));
        if (key == GLFW_KEY_GRAVE_ACCENT && action == GLFW_PRESS) {
            *s->open = !*s->open;
            return;
        }
        if (!*s->open || (action != GLFW_PRESS && action != GLFW_REPEAT)) return;
        switch (key) {
        case GLFW_KEY_ENTER:
            s->console->exec(*s->input);
            s->input->clear();
            break;
        case GLFW_KEY_BACKSPACE:
            if (!s->input->empty()) s->input->pop_back();
            break;
        case GLFW_KEY_TAB: {
            const auto matches = s->console->complete(*s->input);
            if (matches.size() == 1) {
                *s->input = matches[0] + " ";
            } else if (!matches.empty()) {
                std::string line;
                for (const auto& m : matches) line += m + "  ";
                s->console->print(line);
            }
            break;
        }
        case GLFW_KEY_ESCAPE:
            *s->open = false;
            break;
        default:
            break;
        }
    });

    (void)console.register_command("screenshot", "screenshot [path] - dump backbuffer to PPM",
                                   [&](std::span<const std::string> args, config::Console& con) {
                                       shot_request =
                                           args.empty() ? "/tmp/vge_console_shot.ppm" : args[0];
                                       con.print("screenshot queued: " + shot_request);
                                   });
    (void)console.register_command("drop", "drop [n] - drop n physics balls (max 512)",
                                   [&](std::span<const std::string> args, config::Console& con) {
                                       const int n =
                                           args.empty() ? 8 : std::atoi(args[0].c_str());
                                       const std::size_t before = balls.size();
                                       drop_balls(n);
                                       con.print(std::format("dropped {} ball(s), {} total",
                                                             balls.size() - before, balls.size()));
                                   });
    (void)console.register_command("quit", "close the window",
                                   [&](std::span<const std::string>, config::Console&) {
                                       glfwSetWindowShouldClose(win->handle(), GLFW_TRUE);
                                   });
    if (console_open) { // test hook: leave something visible for screenshots
        console.exec("cvarlist");
        console_input = "cam_radius 3";
        if (std::getenv("VGE_BENCH_DEMO") != nullptr) console.exec("test_benchmark 64 90");
    }

    // ---- Core systems (Plan §4.5-§4.7): game clock + action input ----
    core::GameClock clock;
    (void)console.register_command("pause", "pause/resume the simulation (§4.5)",
                                   [&](std::span<const std::string>, config::Console& con) {
                                       clock.set_paused(!clock.paused());
                                       con.print(clock.paused() ? "paused" : "resumed");
                                   });
    platform::InputSystem input;
    input.push_context("Gameplay");
    const platform::ActionId act_quit = input.define_action(
        "Gameplay", "Quit", {{platform::InputSource::key, GLFW_KEY_ESCAPE}});
    const platform::ActionId act_drop = input.define_action(
        "Gameplay", "DropBalls", {{platform::InputSource::key, GLFW_KEY_B}});
    const platform::ActionId act_kick = input.define_action(
        "Gameplay", "Kick", {{platform::InputSource::key, GLFW_KEY_SPACE}});
    const platform::ActionId act_next_character = input.define_action(
        "Gameplay", "NextCharacter", {{platform::InputSource::key, GLFW_KEY_TAB}});
    const platform::ActionId act_auto = input.define_action(
        "Gameplay", "AutoAnimation", {{platform::InputSource::key, GLFW_KEY_A}});
    const std::array animation_actions = {
        input.define_action("Gameplay", "Idle", {{platform::InputSource::key, GLFW_KEY_1}}),
        input.define_action("Gameplay", "Walk", {{platform::InputSource::key, GLFW_KEY_2}}),
        input.define_action("Gameplay", "Run", {{platform::InputSource::key, GLFW_KEY_3}}),
        input.define_action("Gameplay", "SitStand", {{platform::InputSource::key, GLFW_KEY_4}}),
        input.define_action("Gameplay", "Action", {{platform::InputSource::key, GLFW_KEY_5}}),
        input.define_action("Gameplay", "React", {{platform::InputSource::key, GLFW_KEY_6}}),
    };
    std::size_t selected_character = 0;

    math::Vector4 last_eye{0.0F, 2.1F, 5.6F, 1.0F}; // kick origin (last camera pos)

    // ---- Event bus (§17.2): input -> gameplay effects decoupling ----
    struct KickEvent {
        math::Vector4 origin;
        float strength = 600.0F; // kg*m/s at 1 m (r=0.3 ball ~113 kg)
    };
    core::EventBus events;
    std::vector<audio::Voice> one_shots;
    auto kick_sub = events.subscribe<KickEvent>([&](const KickEvent& e) {
        for (const auto b : balls) {
            const math::Vector4 pos = phys_world->position(b);
            const math::Vector4 delta = pos - e.origin;
            const float dist = std::max(delta.length3_squared(), 1.0F); // |d|^2
            const math::Vector4 dir = (delta + math::Vector4{0, 1.0F, 0, 0}).normalized3();
            phys_world->apply_impulse(b, dir * (e.strength / dist));
        }
        if (audio_eng) {
            const auto thud = audio::Clip::sine(90.0F, 0.18F);
            if (auto v = audio_eng->play(thud, {.bus = audio::Bus::sfx,
                                                .spatial = false, .gain = 0.25F});
                v.has_value()) {
                one_shots.push_back(std::move(*v));
            }
        }
    });
    // §16.2: VRAM budget snapshot for the HUD (refreshed every 30 frames).
    gpu::BudgetStats vram{};
    // §16.4: in-engine benchmark harness — drop N balls, measure physics for
    // F frames, report avg/min/max step time through the console.
    struct BenchState {
        int frames_left = 0;
        int frames_total = 0;
        double sum_ms = 0.0, min_ms = 1e9, max_ms = 0.0;
    } bench;
    (void)console.register_command(
        "test_benchmark", "test_benchmark [balls=128] [frames=180] - physics load benchmark",
        [&](std::span<const std::string> args, config::Console& con) {
            const int n = args.size() > 0 ? std::atoi(args[0].c_str()) : 128;
            const int f = args.size() > 1 ? std::atoi(args[1].c_str()) : 180;
            drop_balls(n);
            bench = BenchState{.frames_left = f, .frames_total = f};
            con.print(std::format("benchmark: {} balls ({} total), {} frames", n, balls.size(), f));
        });
    (void)console.register_command("kick", "radial impulse on all balls from the camera",
                                   [&](std::span<const std::string>, config::Console& con) {
                                       events.publish(KickEvent{last_eye});
                                       con.print("kick!");
                                   });

    std::println("rendering — close the window or press ESC to quit");
    const auto t0 = std::chrono::steady_clock::now();
    auto prev_frame = t0;
    float fps_ema = 60.0F;
    std::uint64_t frame_number = 0;

    while (!win->should_close()) {
        const bool console_was_open = console_open; // ESC may close it this frame
        platform::Window::poll_events();
        input.begin_frame();
        input.poll(*win);
        if (!console_open && !console_was_open && input.pressed(act_quit)) {
            break;
        }
        if (!console_open && !console_was_open && input.pressed(act_drop)) {
            drop_balls(8);
        }
        if (!console_open && !console_was_open && input.pressed(act_kick)) {
            events.publish(KickEvent{last_eye});
        }
        if (!console_open && !console_was_open) {
            if (input.pressed(act_next_character)) {
                selected_character = (selected_character + 1) % characters.size();
            }
            Character& selected = characters[selected_character];
            if (input.pressed(act_auto)) {
                selected.auto_play = !selected.auto_play;
                selected.manual_after = ManualContinuation::none;
                if (selected.auto_play) start_demo_step(selected);
            }
            for (std::size_t i = 0; i < animation_actions.size(); ++i) {
                if (input.pressed(animation_actions[i])) {
                    manual_action(selected, static_cast<int>(i + 1));
                }
            }
        }

        const auto frame_now = std::chrono::steady_clock::now();
        const float dt = std::chrono::duration<float>(frame_now - prev_frame).count();
        prev_frame = frame_now;
        if (dt > 0.0F) fps_ema = fps_ema * 0.95F + (1.0F / dt) * 0.05F;

        cpu_prof.begin_frame();
        if (frame_number % 30 == 0) vram = alloc->device_local_budget();
        if (bench.frames_left > 0) {
            double phys_ms = 0.0;
            for (const auto& z : cpu_prof.zones()) {
                if (z.name == "physics") phys_ms = z.ms_last;
            }
            bench.sum_ms += phys_ms;
            bench.min_ms = std::min(bench.min_ms, phys_ms);
            bench.max_ms = std::max(bench.max_ms, phys_ms);
            if (--bench.frames_left == 0) {
                console.print(std::format(
                    "benchmark done: {} balls - avg {:.3f} ms, min {:.3f}, max {:.3f}",
                    balls.size(), bench.sum_ms / bench.frames_total, bench.min_ms,
                    bench.max_ms));
            }
        }

        // Game clock (§4.5): anim_speed drives time dilation; advance returns
        // the fixed sim ticks to run this frame. t = scaled game time.
        clock.set_time_scale(static_cast<double>(cvars.get_float("anim_speed", 1.0)));
        const std::uint32_t sim_ticks = clock.advance(dt);
        const float t = static_cast<float>(clock.time());

        // Rebuild the HUD quad batch (FPS + captions) and upload it.
        if (hud_enabled) {
            hud_quads.clear();
            const auto& solid_cell = atlas_result->glyphs[0];
            auto append_panel = [&](float x0, float y0, float x1, float y1, float alpha) {
                ui::UiQuad panel{};
                panel.x0 = x0;
                panel.y0 = y0;
                panel.x1 = x1;
                panel.y1 = y1;
                panel.uv0[0] = solid_cell.uv0[0] + 0.001F;
                panel.uv0[1] = solid_cell.uv0[1] + 0.001F;
                panel.uv1[0] = solid_cell.uv1[0] - 0.001F;
                panel.uv1[1] = solid_cell.uv1[1] - 0.001F;
                panel.color[0] = 0.02F;
                panel.color[1] = 0.03F;
                panel.color[2] = 0.05F;
                panel.color[3] = alpha;
                hud_quads.push_back(panel);
            };
            append_panel(12.0F, 26.0F, static_cast<float>(extent.width) - 12.0F, 102.0F,
                         0.68F);
            append_panel(12.0F, static_cast<float>(extent.height) - 124.0F,
                         static_cast<float>(extent.width) - 12.0F,
                         static_cast<float>(extent.height) - 8.0F, 0.68F);
            ui::layout_text(*atlas_result, "vulcanGE - animation blending playground",
                            24.0F, 44.0F, 30.0F, hud_quads);
            double phys_ms = 0.0;
            for (const auto& z : cpu_prof.zones()) {
                if (z.name == "physics") phys_ms = z.ms_ema;
            }
            const std::string stats = std::format(
                "{:.1f} fps ({:.2f} ms) - phys {:.2f} ms ({} balls) - scene {}/{}{}"
                " - ` console: drop N, pause",
                fps_ema, 1000.0F / fps_ema, phys_ms, balls.size(), scene_updated,
                scene.size(),
                clock.paused()      ? " [PAUSED]"
                : clock.time_scale() != 1.0 ? std::format(" [x{:.2f}]", clock.time_scale())
                                            : "");
            ui::layout_text(*atlas_result, stats, 24.0F, 74.0F, 20.0F, hud_quads);
            float character_y = static_cast<float>(extent.height) - 112.0F;
            for (std::size_t i = 0; i < characters.size(); ++i) {
                const Character& c = characters[i];
                const auto* clip = c.player.current_clip();
                const std::string blend = c.player.transitioning()
                                              ? std::format(" | blend {:.0f}%",
                                                            c.player.transition_progress() * 100.0F)
                                              : "";
                ui::layout_text(*atlas_result,
                                std::format("{} {} | {} | {}{}", i == selected_character ? ">" : " ",
                                            c.name, clip != nullptr ? clip->name : "<none>",
                                            c.auto_play ? "auto" : "manual", blend),
                                24.0F, character_y, 16.0F, hud_quads);
                character_y += 21.0F;
            }
            const Character& selected = characters[selected_character];
            ui::layout_text(
                *atlas_result,
                std::format("Tab select ({}) | A auto {} | 1 idle 2 walk 3 run 4 sit/stand "
                            "5 cheer/dance 6 hit/wave | ESC quit",
                            selected.name, selected.auto_play ? "on" : "off"),
                24.0F, static_cast<float>(extent.height) - 43.0F, 16.0F, hud_quads);
            ui::layout_text(*atlas_result,
                            audio_eng ? "B balls | Space kick | ` console | audio on"
                                      : "B balls | Space kick | ` console | audio off",
                            24.0F, static_cast<float>(extent.height) - 21.0F, 16.0F,
                            hud_quads);
            if (console_open) {
                // Translucent panel over the top of the screen.
                const float panel_h = static_cast<float>(extent.height) * 0.45F;
                const auto& cell = atlas_result->glyphs[0]; // reserved solid cell
                ui::UiQuad panel{};
                panel.x1 = static_cast<float>(extent.width);
                panel.y1 = panel_h;
                panel.uv0[0] = cell.uv0[0] + 0.001F;
                panel.uv0[1] = cell.uv0[1] + 0.001F;
                panel.uv1[0] = cell.uv1[0] - 0.001F;
                panel.uv1[1] = cell.uv1[1] - 0.001F;
                panel.color[0] = 0.02F;
                panel.color[1] = 0.03F;
                panel.color[2] = 0.05F;
                panel.color[3] = 0.85F;
                hud_quads.push_back(panel);

                // Input line at the panel bottom, log tail above it.
                const std::string prompt = "] " + console_input + "_";
                ui::layout_text(*atlas_result, prompt, 12.0F, panel_h - 12.0F, 17.0F,
                                hud_quads);
                const auto lines = console.log_lines();
                float y = panel_h - 38.0F;
                for (auto it = lines.rbegin(); it != lines.rend() && y > 24.0F; ++it) {
                    ui::layout_text(*atlas_result, *it, 12.0F, y, 16.0F, hud_quads);
                    y -= 20.0F;
                }
            }
            // §16.2 perf panel: GPU pass timings + CPU zones (top-right).
            {
                const float px = static_cast<float>(extent.width) - 260.0F;
                float py = 44.0F;
                if (pass_ts) {
                    for (const auto& s : pass_ts->stats()) {
                        ui::layout_text(*atlas_result,
                                        std::format("gpu {:<14} {:.3f} ms", s.name, s.ms),
                                        px, py, 14.0F, hud_quads);
                        py += 16.0F;
                    }
                }
                for (const auto& z : cpu_prof.zones()) {
                    ui::layout_text(*atlas_result,
                                    std::format("cpu {:<14} {:.3f} ms", z.name, z.ms_ema),
                                    px, py, 14.0F, hud_quads);
                    py += 16.0F;
                }
                ui::layout_text(*atlas_result,
                                std::format("vram {} / {} MB", vram.usage_bytes >> 20,
                                            vram.budget_bytes >> 20),
                                px, py, 14.0F, hud_quads);
            }
            hud_quads.resize(std::min(hud_quads.size(), hud_max_quads));
            (void)hud_quad_buf->write(
                std::span<const std::byte>(
                    reinterpret_cast<const std::byte*>(hud_quads.data()),
                    hud_quads.size() * sizeof(ui::UiQuad)));
        }

        // Orbiting camera.
        const float cam_radius = static_cast<float>(cvars.get_float("cam_radius", 5.6));
        const float angle = t * 0.22F;
        core::Camera camera =
            core::Camera::look_at({cam_radius * std::sin(angle), 2.1F,
                                   cam_radius * std::cos(angle), 1.0F},
                                  {0, 0.9F, 0, 1.0F}, {0, 1, 0, 0});
        camera.aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
        const math::Vector4 eye = camera.position;
        last_eye = eye;
        std::erase_if(one_shots, [](const audio::Voice& v) { return !v.playing(); });
        const math::Matrix4x4 view = camera.view();
        const math::Matrix4x4 proj = camera.proj();
        const math::Matrix4x4 vp = camera.view_proj();

        if (audio_eng) {
            const math::Vector4 fwd = camera.forward();
            audio_eng->set_listener({.x = eye.x, .y = eye.y, .z = eye.z},
                                    {.x = fwd.x, .y = fwd.y, .z = fwd.z}, {.x = 0, .y = 1, .z = 0});
            audio_eng->update(dt, clock.paused());
        }

        FrameUBO ubo{};
        ubo.view = view;
        ubo.proj = proj;
        ubo.light_dir[0] = light_dir.x; ubo.light_dir[1] = light_dir.y;
        ubo.light_dir[2] = light_dir.z;
        ubo.camera_pos[0] = eye.x; ubo.camera_pos[1] = eye.y; ubo.camera_pos[2] = eye.z;
        render::extract_frustum_planes(vp,
                                       *reinterpret_cast<math::Vector4(*)[6]>(ubo.frustum_planes));
        ubo.inv_view_proj = vp.inverse();
        (void)frame_ubo->write(
            std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ubo), sizeof(ubo)));

        // CSM cascades follow the orbiting camera (§6.1 log splits).
        const auto cascades = render::compute_shadow_cascades(
            vp.inverse(), camera.near_plane, 30.0F, light_dir, render::max_shadow_cascades);
        std::vector<std::uint32_t> light_data(cascades.size() * light_uints_per_cascade);
        for (std::size_t i = 0; i < cascades.size(); ++i) {
            std::uint32_t* dst = light_data.data() + i * light_uints_per_cascade;
            std::memcpy(dst, &cascades[i].light_vp.cols[0].x, sizeof(float) * 16);
            for (std::size_t pl = 0; pl < 6; ++pl) {
                std::memcpy(dst + 16 + pl * 4, &cascades[i].frustum_planes[pl],
                            sizeof(float) * 4);
            }
            lighting_push.splits[i] = cascades[i].split_distance;
        }
        (void)light_buf->write(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(light_data.data()), light_data.size() * 4));

        // Fixed-tick clip playback/crossfades -> CPU pose -> GPU palette.
        auto anim_zone = cpu_prof.scope("anim_pose");
        for (std::uint32_t tick = 0; tick < sim_ticks; ++tick) {
            for (auto& c : characters) {
                update_character(c, static_cast<float>(clock.tick_dt()));
            }
        }
        for (auto& c : characters) {
            anim::compose_skinning(c.scene.skeleton, c.player.pose(), c.pose);
            (void)c.palette_buf.write(std::span<const std::byte>(
                reinterpret_cast<const std::byte*>(c.pose.data()),
                c.pose.size() * sizeof(math::Matrix4x4)));
        }
        anim_zone.~ScopedZone();

        // Fixed-step physics on the task graph, ticked by the game clock
        // (§4.5/§11.4); render interpolates between tick snapshots.
        {
            VGE_PROFILE_ZONE(cpu_prof, "physics");
            for (std::uint32_t i = 0; i < sim_ticks; ++i) {
                phys_world->step(static_cast<float>(clock.tick_dt()));
            }
        }
        const float phys_alpha = static_cast<float>(clock.tick_alpha());
        {
            VGE_PROFILE_ZONE(cpu_prof, "scene_sync");
            for (std::size_t i = 0; i < balls.size(); ++i) {
                const math::Vector4 pos =
                    phys_world->interpolated_position(balls[i], phys_alpha);
                scene.set_local(ball_nodes[i], trs({pos.x, pos.y, pos.z, 0}, 0.0F, ball_radius));
            }
            scene_updated = scene.update_world(); // single flat pass (§4.2)
        }

        std::uint32_t image_index = 0;
        const VkResult ar =
            vkAcquireNextImageKHR(dev->handle(), sc->handle(), UINT64_MAX,
                                  acquire_sem->handle(), VK_NULL_HANDLE, &image_index);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
            vkDeviceWaitIdle(dev->handle());
            sc = gpu::Swapchain::create(*dev, *surface,
                                        {.extent = win->framebuffer_extent(),
                                         .extra_usage = sc_extra},
                                        sc->handle());
            if (!sc) break;
            extent = sc->extent();
            std::fill(image_presented.begin(), image_presented.end(), false);
            continue;
        }
        if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) break;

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
                            .format = VK_FORMAT_R8G8B8A8_UNORM});
        const render::TextureHandle backbuffer = fg.import_texture(
            "backbuffer", sc->image(image_index), sc->image_view(image_index), sc->format(),
            extent, image_presented[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                                 : VK_IMAGE_LAYOUT_UNDEFINED);
        image_presented[image_index] = true;

        // Pass 1: GPU skinning for all characters.
        fg.add_compute_pass("skinning", {}, {},
                            [&](const render::PassContext& ctx) {
                                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                  skinning_pipeline->handle());
                                const VkDescriptorSet set = bindless->set();
                                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                        skinning_pipeline->layout(), 0, 1, &set, 0,
                                                        nullptr);
                                for (const auto& c : characters) {
                                    const SkinningPush push{.bind_vert_buf = c.i_bind,
                                                            .skin_attr_buf = c.i_skin,
                                                            .palette_buf = c.i_palette,
                                                            .out_vert_buf = c.i_out,
                                                            .vertex_count = c.vertex_count};
                                    vkCmdPushConstants(ctx.cmd, skinning_pipeline->layout(),
                                                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                                       &push);
                                    vkCmdDispatch(ctx.cmd, (c.vertex_count + 63) / 64, 1, 1);
                                }
                                for (const auto& c : characters) {
                                    const VkBufferMemoryBarrier2 bb{
                                        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                                        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .buffer = c.out_vert_buf.handle(), .offset = 0,
                                        .size = VK_WHOLE_SIZE};
                                    const VkDependencyInfo dep{
                                        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .bufferMemoryBarrierCount = 1,
                                        .pBufferMemoryBarriers = &bb};
                                    vkCmdPipelineBarrier2(ctx.cmd, &dep);
                                }
                            });

        // Pass 2: depth prepass (ground + characters).
        const render::Attachment depth_clear{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass("prepass", {}, {}, depth_clear,
                             [&](const render::PassContext& ctx) {
                                 set_viewport_scissor(ctx.cmd, extent);
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   prepass_pipeline->handle());
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         prepass_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 draw_ground(ctx, *prepass_pipeline, 0);
                                 draw_balls(ctx, *prepass_pipeline, 4);
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   skinned_prepass_pipeline->handle());
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         skinned_prepass_pipeline->layout(), 0, 1,
                                                         &set, 0, nullptr);
                                 for (const auto& c : characters) {
                                     draw_character(ctx, *skinned_prepass_pipeline, c);
                                 }
                             });

        // Pass 2.5: CSM atlas — meshlet casters (ground + balls), 4 quadrant
        // viewports in one pass. Skinned characters receive but don't cast
        // yet (needs a skinned caster path).
        const render::TextureHandle shadow_atlas = fg.create_texture(
            "csm_atlas", {.width = shadow_atlas_size, .height = shadow_atlas_size,
                          .format = VK_FORMAT_D32_SFLOAT});
        const render::Attachment atlas_clear{
            .texture = shadow_atlas, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass("csm_casters", {}, {}, atlas_clear,
                             [&](const render::PassContext& ctx) {
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   shadow_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         shadow_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 for (std::uint32_t c = 0; c < render::max_shadow_cascades; ++c) {
                                     const std::uint32_t qx = (c % 2) * cascade_size;
                                     const std::uint32_t qy = (c / 2) * cascade_size;
                                     const VkViewport cvp{static_cast<float>(qx),
                                                          static_cast<float>(qy),
                                                          static_cast<float>(cascade_size),
                                                          static_cast<float>(cascade_size), 0, 1};
                                     const VkRect2D csc{{static_cast<std::int32_t>(qx),
                                                         static_cast<std::int32_t>(qy)},
                                                        {cascade_size, cascade_size}};
                                     vkCmdSetViewport(ctx.cmd, 0, 1, &cvp);
                                     vkCmdSetScissor(ctx.cmd, 0, 1, &csc);
                                     draw_caster(ctx, *mesh_ground, scene.world(ground_node), 0,
                                                 light_buf_idx, c);
                                     for (const core::NodeId n : ball_nodes) {
                                         draw_caster(ctx, *mesh_ball, scene.world(n), 4,
                                                     light_buf_idx, c);
                                     }
                                 }
                             });

        // Pass 3: G-Buffer (ground + characters).
        const std::array gbuffer_atts{
            render::Attachment{.texture = gb_normal, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_albedo, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_material, .clear = {.color = {{0, 0, 0, 0}}}},
        };
        const render::Attachment depth_load{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE};
        fg.add_graphics_pass("gbuffer", {}, gbuffer_atts, depth_load,
                             [&](const render::PassContext& ctx) {
                                 set_viewport_scissor(ctx.cmd, extent);
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   gbuffer_pipeline->handle());
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         gbuffer_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 draw_ground(ctx, *gbuffer_pipeline, 0);
                                 draw_balls(ctx, *gbuffer_pipeline, 4);
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   skinned_pipeline->handle());
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         skinned_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 for (const auto& c : characters) {
                                     draw_character(ctx, *skinned_pipeline, c);
                                 }
                             });

        // Pass 4: lighting (shadows/AO off in this demo).
        const std::array lighting_reads{gb_normal, gb_albedo, gb_material, depth, shadow_atlas};
        const render::Attachment scene_att{.texture = scene_color,
                                           .clear = {.color = {{0, 0, 0, 0}}}};
        fg.add_graphics_pass("lighting", lighting_reads, {&scene_att, 1}, std::nullopt,
                             [&](const render::PassContext& ctx) {
                                 set_viewport_scissor(ctx.cmd, extent);
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   lighting_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         lighting_pipeline->layout(), 0, 1, &set,
                                                         0, nullptr);
                                 vkCmdPushConstants(ctx.cmd, lighting_pipeline->layout(),
                                                    VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                                    sizeof(lighting_push), &lighting_push);
                                 vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
                             });

        // Pass 5: present blit.
        const render::Attachment back_att{.texture = backbuffer,
                                          .clear = {.color = {{0, 0, 0, 1}}}};
        fg.add_graphics_pass("present_blit", {&scene_color, 1}, {&back_att, 1}, std::nullopt,
                             [&](const render::PassContext& ctx) {
                                 set_viewport_scissor(ctx.cmd, extent);
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   present_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         present_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 const std::uint32_t idx = scene_tex_index;
                                 vkCmdPushConstants(ctx.cmd, present_pipeline->layout(),
                                                    VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(idx),
                                                    &idx);
                                 vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
                             });
        // Pass 6: HUD text (MSDF batch, alpha-blended over the backbuffer).
        if (hud_enabled && !hud_quads.empty()) {
            const render::Attachment hud_att{.texture = backbuffer,
                                             .load_op = VK_ATTACHMENT_LOAD_OP_LOAD};
            fg.add_graphics_pass("hud", {}, {&hud_att, 1}, std::nullopt,
                                 [&](const render::PassContext& ctx) {
                                     set_viewport_scissor(ctx.cmd, extent);
                                     vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                       ui_pipeline->handle());
                                     const VkDescriptorSet set = bindless->set();
                                     vkCmdBindDescriptorSets(ctx.cmd,
                                                             VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                             ui_pipeline->layout(), 0, 1, &set, 0,
                                                             nullptr);
                                     const std::uint32_t push[4] = {hud_quad_buf_idx, extent.width,
                                                                    extent.height, hud_atlas_idx};
                                     vkCmdPushConstants(ctx.cmd, ui_pipeline->layout(),
                                                        VK_SHADER_STAGE_VERTEX_BIT |
                                                            VK_SHADER_STAGE_FRAGMENT_BIT,
                                                        0, sizeof(push), push);
                                     vkCmdDraw(ctx.cmd,
                                               static_cast<std::uint32_t>(hud_quads.size()) * 6, 1,
                                               0, 0);
                                 });
        }
        fg.present(backbuffer);

        auto compiled = fg.compile(*alloc);
        if (!compiled) {
            std::println(stderr, "frame graph compile failed: {}", compiled.error().message());
            break;
        }

        // Bindless registration (fixed order; indices tracked for pushes).
        bindless->reset_buffers();
        bindless->reset_textures();
        bindless->reset_storage_images();
        std::uint32_t next_buf = 0;
        auto reg_buf = [&](VkBuffer h, VkDeviceSize size) {
            const std::uint32_t idx = next_buf++;
            (void)bindless->register_buffer(h, size);
            return idx;
        };
        (void)reg_buf(mesh_ground->meshlet_buffer(),
                      mesh_ground->meshlet_count() * sizeof(render::GpuMeshlet));
        (void)reg_buf(mesh_ground->vertex_buffer(),
                      mesh_ground->vertex_count() * render::vertex_floats * sizeof(float));
        (void)reg_buf(mesh_ground->vertex_indices_buffer(), VK_WHOLE_SIZE);
        (void)reg_buf(mesh_ground->triangle_indices_buffer(), VK_WHOLE_SIZE);
        (void)reg_buf(mesh_ball->meshlet_buffer(),
                      mesh_ball->meshlet_count() * sizeof(render::GpuMeshlet));
        (void)reg_buf(mesh_ball->vertex_buffer(),
                      mesh_ball->vertex_count() * render::vertex_floats * sizeof(float));
        (void)reg_buf(mesh_ball->vertex_indices_buffer(), VK_WHOLE_SIZE);
        (void)reg_buf(mesh_ball->triangle_indices_buffer(), VK_WHOLE_SIZE);
        for (auto& c : characters) {
            c.i_bind = reg_buf(c.bind_vert_buf.handle(), VK_WHOLE_SIZE);
            c.i_skin = reg_buf(c.skin_attr_buf.handle(), VK_WHOLE_SIZE);
            c.i_palette = reg_buf(c.palette_buf.handle(), VK_WHOLE_SIZE);
            c.i_out = reg_buf(c.out_vert_buf.handle(), VK_WHOLE_SIZE);
            c.i_index = reg_buf(c.index_buf.handle(), VK_WHOLE_SIZE);
        }
        std::uint32_t next_tex = 0;
        auto reg_tex = [&](VkImageView v) {
            const std::uint32_t idx = next_tex++;
            (void)bindless->register_texture(v, sampler);
            return idx;
        };
        ground_tex_index = reg_tex(ground_tex.view());
        ball_tex_index = reg_tex(ball_tex.view());
        characters[0].tex_index = reg_tex(fox_tex.view());
        characters[1].tex_index = reg_tex(mage_tex.view());
        characters[2].tex_index = reg_tex(robot_tex.view());
        lighting_push.normal_idx = reg_tex(fg.texture_view(gb_normal));
        lighting_push.albedo_idx = reg_tex(fg.texture_view(gb_albedo));
        lighting_push.material_idx = reg_tex(fg.texture_view(gb_material));
        scene_tex_index = reg_tex(fg.texture_view(scene_color));
        lighting_push.depth_idx = reg_tex(fg.texture_view(depth));
        lighting_push.ao_idx = invalid_index; // AO off
        lighting_push.shadow_idx = reg_tex(fg.texture_view(shadow_atlas));
        lighting_push.light_buf = reg_buf(light_buf->handle(), VK_WHOLE_SIZE);
        light_buf_idx = lighting_push.light_buf;
        lighting_push.cluster_buf = invalid_index;
        hud_quad_buf_idx = reg_buf(hud_quad_buf->handle(), VK_WHOLE_SIZE);
        if (hud_enabled) hud_atlas_idx = reg_tex(atlas_tex->view());
        lighting_push.lights_buf = invalid_index;
        lighting_push.light_count = 0;
        bindless->bind_frame_ubo(frame_ubo->handle(), sizeof(FrameUBO));

        pool->reset();
        auto cmd = pool->allocate();
        const VkCommandBufferBeginInfo begin_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vkBeginCommandBuffer(*cmd, &begin_ci);
        if (pass_ts) pass_ts->begin_frame(*cmd);
        fg.execute(*cmd);
        vkEndCommandBuffer(*cmd);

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
        vkQueueSubmit2(dev->graphics_queue(), 1, &submit, fence->handle());
        (void)fence->wait(5s); // simple CPU-throttled loop; vsync paces presentation
        fence->reset();

        const VkSwapchainKHR swapchain = sc->handle();
        const VkSemaphore render_done = render_sems[image_index].handle();
        const VkPresentInfoKHR present_info{
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &render_done,
            .swapchainCount = 1, .pSwapchains = &swapchain, .pImageIndices = &image_index};
        const VkResult pr = vkQueuePresentKHR(dev->graphics_queue(), &present_info);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) {
            vkDeviceWaitIdle(dev->handle());
            sc = gpu::Swapchain::create(*dev, *surface,
                                        {.extent = win->framebuffer_extent(),
                                         .extra_usage = sc_extra},
                                        sc->handle());
            if (!sc) break;
            extent = sc->extent();
            std::fill(image_presented.begin(), image_presented.end(), false);
        }
        // Debug screenshot hook: VGE_SHOT_FRAME=N VGE_SHOT_PATH=out.ppm
        if (shot_frame > 0 && frame_number == static_cast<std::uint64_t>(shot_frame)) {
            capture_screenshot(*alloc, sc->image(image_index), sc->format(), extent, shot_path);
            shot_frame = 0; // once
        }
        if (!shot_request.empty()) {
            capture_screenshot(*alloc, sc->image(image_index), sc->format(), extent,
                               shot_request.c_str());
            shot_request.clear();
        }
        if (kick_frame > 0 && frame_number == static_cast<std::uint64_t>(kick_frame)) {
            events.publish(KickEvent{last_eye});
        }
        cpu_prof.end_frame();
        ++frame_number;
        if (frame_number % 300 == 0) {
            std::println("frame {} ({}s)", frame_number, static_cast<int>(t));
        }
    }

    vkDeviceWaitIdle(dev->handle());
    fg.set_timestamps(nullptr);
    fg.reset();
    vkDestroySampler(dev->handle(), sampler, nullptr);
    sc = {};
    vkDestroySurfaceKHR(inst->handle(), *surface, nullptr);
    std::println("exited after {} frames", frame_number);
    return 0;
}
