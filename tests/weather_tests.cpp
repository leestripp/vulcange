// Weather / lit particles end-to-end (Plan §5.7 extension, §6.4): GPU rain
// simulation (deterministic hash spawn, slanted fall, ground respawn) ->
// velocity-stretched streak billboards whose fragments take their light from
// the volumetric fog froxel grid (16x9x24 log-z) — drops inside the dense
// height-fog band glow, drops above it stay dark. The fragment shader
// accumulates per-band (low/high altitude) count + luminance statistics;
// readback proves the low band is lit far more strongly, and a weather
// on/off frame pair proves the streaks render. Full chain: fog volume ->
// prepass -> G-Buffer -> lighting -> rain (additive) -> fog apply -> present.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include <doctest/doctest.h>

#include <vge/gpu/gpu.hpp>
#include <vge/math/math.hpp>
#include <vge/platform/window.hpp>
#include <vge/render/bindless_table.hpp>
#include <vge/render/csm.hpp>
#include <vge/render/frame_graph.hpp>
#include <vge/render/meshlet.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

namespace {

[[nodiscard]] bool vulkan_available() {
    return gpu::Instance::create({.enable_validation = false}).has_value();
}

struct GroundMesh {
    std::vector<float> vertices;
    std::vector<std::uint32_t> indices;
};

[[nodiscard]] GroundMesh make_ground_plane(float half_extent, float y) {
    GroundMesh m;
    const float h = half_extent;
    const float verts[4][8] = {
        {-h, y, -h, 0, 1, 0, 0, 0},
        {h, y, -h, 0, 1, 0, 1, 0},
        {h, y, h, 0, 1, 0, 1, 1},
        {-h, y, h, 0, 1, 0, 0, 1},
    };
    for (const auto& v : verts) {
        m.vertices.insert(m.vertices.end(), v, v + 8);
    }
    m.indices = {0, 2, 1, 0, 3, 2};
    return m;
}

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

struct FogVolumePush {
    std::uint32_t volume_buf;
    float density;
    float fog_y;
    float falloff;
    float z_near;
    float z_far;
    std::uint32_t full_w;
    std::uint32_t full_h;
    float sun_color[3];
    std::uint32_t pad0;
};

struct FogApplyPush {
    std::uint32_t scene_tex;
    std::uint32_t depth_tex;
    std::uint32_t volume_buf;
    std::uint32_t dst_img;
    float z_near;
    float z_far;
    float fog_max_dist;
    std::uint32_t full_w;
    std::uint32_t full_h;
    std::uint32_t pad0;
    std::uint32_t pad1;
    std::uint32_t pad2;
};

struct WeatherSimPush {
    std::uint32_t particle_buf;
    std::uint32_t particle_count;
    float dt;
    float ground_y;
    float box_min_x;
    float box_min_y;
    float box_min_z;
    float box_size_x;
    float box_size_y;
    float box_size_z;
};

struct WeatherPush { // one block, VERTEX|FRAGMENT (48 bytes)
    std::uint32_t particle_buf;
    float width;
    float streak_len;
    std::uint32_t pad0;
    std::uint32_t volume_buf;
    std::uint32_t stats_buf;
    float z_near;
    float z_far;
    float fog_y;
    float intensity;
    std::uint32_t full_w;
    std::uint32_t full_h;
};

struct WeatherStatsPush {
    std::uint32_t particle_buf;
    std::uint32_t volume_buf;
    std::uint32_t stats_buf;
    std::uint32_t particle_count;
    float z_near;
    float z_far;
    float fog_y;
    std::uint32_t pad0;
};

constexpr std::uint32_t invalid_index = 0xFFFFFFFFu;
constexpr std::uint32_t froxel_count = 16 * 9 * 24;
constexpr std::uint32_t drop_count = 4096;
constexpr float fog_y = -1.0F;

void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D e) {
    const VkViewport vp{0, 0, static_cast<float>(e.width), static_cast<float>(e.height), 0, 1};
    const VkRect2D sc{{0, 0}, e};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

} // namespace

TEST_CASE("Weather: fog-lit rain streaks through the froxel volume" *
          doctest::skip(!vulkan_available())) {
    auto win = platform::Window::create({.title = "vge_weather_test", .width = 320, .height = 240});
    REQUIRE(win.has_value());
    auto exts = platform::Window::required_instance_extensions();
    REQUIRE(exts.has_value());
    auto inst = gpu::Instance::create({.required_extensions = *exts});
    REQUIRE(inst.has_value());
    auto surface = win->create_surface(inst->handle());
    REQUIRE(surface.has_value());
    auto dev = gpu::Device::create(*inst, {.surface = *surface});
    REQUIRE_MESSAGE(dev.has_value(), dev.error().message());
    REQUIRE_MESSAGE(dev->info().features.mesh_shader, "test requires VK_EXT_mesh_shader");
    auto alloc = gpu::Allocator::create(*inst, *dev);
    REQUIRE(alloc.has_value());
    auto sc = gpu::Swapchain::create(*dev, *surface, {.extent = {320, 240}});
    REQUIRE(sc.has_value());
    const VkExtent2D extent = sc->extent();

    auto bindless = render::BindlessTable::create(*dev);
    REQUIRE(bindless.has_value());

    const auto draw_mesh_tasks = reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(
        vkGetDeviceProcAddr(dev->handle(), "vkCmdDrawMeshTasksEXT"));
    REQUIRE(draw_mesh_tasks != nullptr);

    // ---- Scene (mirrors the fog test): ground plane, camera at (0,0,2.8) --
    const GroundMesh ground = make_ground_plane(15.0F, -1.2F);
    auto mesh_ground = render::MeshletSet::create(*alloc, ground.vertices, ground.indices, "gnd");
    REQUIRE(mesh_ground.has_value());

    auto fog_volume_buf = gpu::Buffer::create(
        *alloc, {.size = VkDeviceSize{froxel_count} * 4 * sizeof(std::uint32_t),
                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 .debug_name = "fog_volume"});
    REQUIRE(fog_volume_buf.has_value());

    auto particle_buf = gpu::Buffer::create(
        *alloc, {.size = VkDeviceSize{drop_count} * 8 * sizeof(std::uint32_t),
                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 .host_visible = true,
                 .debug_name = "rain_drops"});
    REQUIRE(particle_buf.has_value());
    {
        const std::vector<std::uint32_t> zeros(drop_count * 8, 0u); // life=0 -> spawn
        REQUIRE(particle_buf->write(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(zeros.data()), zeros.size() * sizeof(std::uint32_t))));
    }

    auto stats_buf = gpu::Buffer::create(
        *alloc, {.size = 4 * sizeof(std::uint32_t),
                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 .host_readable = true,
                 .debug_name = "rain_stats"});
    REQUIRE(stats_buf.has_value());
    {
        const std::uint32_t zeros[4] = {0, 0, 0, 0};
        REQUIRE(stats_buf->write(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(zeros), sizeof(zeros))));
    }

    auto frame_ubo = gpu::Buffer::create(*alloc, {.size = sizeof(FrameUBO),
                                                  .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                                  .host_visible = true,
                                                  .debug_name = "frame_ubo"});
    REQUIRE(frame_ubo.has_value());
    const math::Matrix4x4 view =
        math::Matrix4x4::look_at_rh({0, 0, 2.8F, 0}, {0, 0, 0, 0}, {0, 1, 0, 0});
    const math::Matrix4x4 proj = math::Matrix4x4::perspective_vulkan(
        1.0472F, static_cast<float>(extent.width) / static_cast<float>(extent.height), 0.1F);
    const math::Matrix4x4 vp = proj * view;
    FrameUBO ubo{};
    ubo.view = view;
    ubo.proj = proj;
    ubo.light_dir[1] = -1.0F;
    ubo.camera_pos[2] = 2.8F;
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

    auto gray_tex = gpu::Image::create(*alloc, {.width = 4, .height = 4,
                                                .format = VK_FORMAT_R8G8B8A8_UNORM,
                                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                .debug_name = "gray"});
    REQUIRE(gray_tex.has_value());
    {
        std::array<std::byte, 4 * 4 * 4> px;
        px.fill(std::byte{180});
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
                .image = gray_tex->handle(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep0{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b0};
            vkCmdPipelineBarrier2(cmd, &dep0);
            const VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {4, 4, 1}};
            vkCmdCopyBufferToImage(cmd, staging->handle(), gray_tex->handle(),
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
                .image = gray_tex->handle(),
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
    auto task_shader = load_module("meshlet.task.spv");
    auto mesh_shader = load_module("meshlet.mesh.spv");
    auto gbuffer_fs = load_module("gbuffer.frag.spv");
    auto fullscreen_vs = load_module("fullscreen.vert.spv");
    auto lighting_fs = load_module("lighting.frag.spv");
    auto present_fs = load_module("present.frag.spv");
    auto fog_volume_cs = load_module("fog_volume.comp.spv");
    auto fog_apply_cs = load_module("fog_apply.comp.spv");
    auto weather_sim_cs = load_module("weather_sim.comp.spv");
    auto weather_stats_cs = load_module("weather_stats.comp.spv");
    auto weather_vs = load_module("weather.vert.spv");
    auto weather_fs = load_module("weather.frag.spv");

    const VkPushConstantRange meshlet_push_range{
        .stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT |
                      VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = sizeof(MeshletPush)};
    const VkPushConstantRange lighting_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = sizeof(LightingPush)};
    const VkPushConstantRange present_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 4};
    const VkPushConstantRange fog_volume_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(FogVolumePush)};
    const VkPushConstantRange fog_apply_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(FogApplyPush)};
    const VkPushConstantRange weather_sim_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(WeatherSimPush)};
    const VkPushConstantRange weather_stats_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(WeatherStatsPush)};
    const VkPushConstantRange weather_push_range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = sizeof(WeatherPush)};

    auto prepass_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &task_shader, .mesh = &mesh_shader,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {meshlet_push_range},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "meshlet_prepass"});
    REQUIRE_MESSAGE(prepass_pipeline.has_value(), prepass_pipeline.error().message());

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
    REQUIRE_MESSAGE(gbuffer_pipeline.has_value(), gbuffer_pipeline.error().message());

    auto lighting_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &lighting_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {lighting_push_range},
               .color_formats = {VK_FORMAT_R8G8B8A8_UNORM},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "lighting"});
    REQUIRE(lighting_pipeline.has_value());

    auto weather_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &weather_vs, .fragment = &weather_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {weather_push_range},
               .color_formats = {VK_FORMAT_R8G8B8A8_UNORM},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = false,
               .depth_compare = VK_COMPARE_OP_GREATER, // reverse-Z
               .cull_mode = VK_CULL_MODE_NONE,
               .blend = gpu::BlendMode::additive,
               .debug_name = "rain_streaks"});
    REQUIRE_MESSAGE(weather_pipeline.has_value(), weather_pipeline.error().message());

    auto fog_volume_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &fog_volume_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {fog_volume_push_range},
               .debug_name = "fog_volume"});
    REQUIRE(fog_volume_pipeline.has_value());

    auto fog_apply_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &fog_apply_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {fog_apply_push_range},
               .debug_name = "fog_apply"});
    REQUIRE(fog_apply_pipeline.has_value());

    auto weather_sim_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &weather_sim_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {weather_sim_push_range},
               .debug_name = "weather_sim"});
    REQUIRE_MESSAGE(weather_sim_pipeline.has_value(), weather_sim_pipeline.error().message());

    auto weather_stats_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &weather_stats_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {weather_stats_push_range},
               .debug_name = "weather_stats"});
    REQUIRE_MESSAGE(weather_stats_pipeline.has_value(), weather_stats_pipeline.error().message());

    auto present_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &present_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {present_push_range},
               .color_formats = {sc->format()},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "present"});
    REQUIRE(present_pipeline.has_value());

    // ---- Rain simulation: 3 fixed steps (spawn + integrate + respawn) ----
    {
        bindless->reset_buffers();
        CHECK(bindless->register_buffer(mesh_ground->meshlet_buffer(),
                                        mesh_ground->meshlet_count() * sizeof(render::GpuMeshlet)) ==
              0);
        CHECK(bindless->register_buffer(mesh_ground->vertex_buffer(),
                                        mesh_ground->vertex_count() * render::vertex_floats *
                                            sizeof(float)) == 1);
        CHECK(bindless->register_buffer(mesh_ground->vertex_indices_buffer(), VK_WHOLE_SIZE) == 2);
        CHECK(bindless->register_buffer(mesh_ground->triangle_indices_buffer(), VK_WHOLE_SIZE) == 3);
        CHECK(bindless->register_buffer(fog_volume_buf->handle(), VK_WHOLE_SIZE) == 4);
        CHECK(bindless->register_buffer(particle_buf->handle(), VK_WHOLE_SIZE) == 5);
        CHECK(bindless->register_buffer(stats_buf->handle(), VK_WHOLE_SIZE) == 6);

        one_time_submit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, weather_sim_pipeline->handle());
            const VkDescriptorSet set = bindless->set();
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    weather_sim_pipeline->layout(), 0, 1, &set, 0, nullptr);
            const WeatherSimPush push{.particle_buf = 5,
                                      .particle_count = drop_count,
                                      .dt = 1.0F / 60.0F,
                                      .ground_y = -1.2F,
                                      .box_min_x = -16.0F,
                                      .box_min_y = -1.0F,
                                      .box_min_z = -24.0F,
                                      .box_size_x = 32.0F,
                                      .box_size_y = 15.0F,
                                      .box_size_z = 28.0F};
            vkCmdPushConstants(cmd, weather_sim_pipeline->layout(),
                               VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            const VkBufferMemoryBarrier2 step_barrier{
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = particle_buf->handle(), .offset = 0, .size = VK_WHOLE_SIZE};
            const VkDependencyInfo step_dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                            .bufferMemoryBarrierCount = 1,
                                            .pBufferMemoryBarriers = &step_barrier};
            for (int step = 0; step < 3; ++step) {
                vkCmdDispatch(cmd, (drop_count + 63) / 64, 1, 1);
                vkCmdPipelineBarrier2(cmd, &step_dep);
            }
        });
    }

    // ---- Frame loop: frame 0 with rain, frame 1 without ----
    auto acquire_sem = gpu::Semaphore::create(*dev);
    REQUIRE(acquire_sem.has_value());
    std::vector<gpu::Semaphore> render_sems;
    for (std::uint32_t i = 0; i < sc->image_count(); ++i) {
        auto sem = gpu::Semaphore::create(*dev);
        REQUIRE(sem.has_value());
        render_sems.push_back(std::move(*sem));
    }
    std::vector<bool> image_presented(sc->image_count(), false);

    const math::Matrix4x4 model = math::Matrix4x4::identity();
    render::FrameGraph fg;
    std::array<std::vector<std::byte>, 2> snapshots;

    auto readback = gpu::Buffer::create(
        *alloc, {.size = VkDeviceSize{extent.width} * extent.height * 4,
                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 .host_readable = true,
                 .debug_name = "readback"});
    REQUIRE(readback.has_value());

    auto draw_ground = [&](const render::PassContext& ctx,
                           const gpu::GraphicsPipeline& pipe) {
        set_viewport_scissor(ctx.cmd, extent);
        vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe.handle());
        const VkDescriptorSet set = bindless->set();
        vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe.layout(), 0, 1,
                                &set, 0, nullptr);
        MeshletPush push{};
        std::memcpy(push.model, model.cols, sizeof(push.model));
        push.texture_index = 0;
        push.meshlet_count = mesh_ground->meshlet_count();
        push.meshlet_buf = 0;
        push.vertex_buf = 1;
        push.vidx_buf = 2;
        push.tidx_buf = 3;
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

    for (int frame = 0; frame < 2; ++frame) {
        std::uint32_t image_index = 0;
        const VkResult ar =
            vkAcquireNextImageKHR(dev->handle(), sc->handle(), UINT64_MAX,
                                  acquire_sem->handle(), VK_NULL_HANDLE, &image_index);
        REQUIRE((ar == VK_SUCCESS || ar == VK_SUBOPTIMAL_KHR));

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
        const render::TextureHandle fogged = fg.create_texture(
            "fogged", {.width = extent.width, .height = extent.height,
                       .format = VK_FORMAT_R8G8B8A8_UNORM,
                       .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        const render::TextureHandle backbuffer = fg.import_texture(
            "backbuffer", sc->image(image_index), sc->image_view(image_index), sc->format(),
            extent, image_presented[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                                 : VK_IMAGE_LAYOUT_UNDEFINED);
        image_presented[image_index] = true;

        // Pass 1: fog volume.
        fg.add_compute_pass("fog_volume", {}, {},
                            [&](const render::PassContext& ctx) {
                                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                  fog_volume_pipeline->handle());
                                const VkDescriptorSet set = bindless->set();
                                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                        fog_volume_pipeline->layout(), 0, 1, &set,
                                                        0, nullptr);
                                FogVolumePush push{};
                                push.volume_buf = 4;
                                push.density = 0.25F;
                                push.fog_y = fog_y;
                                push.falloff = 1.5F;
                                push.z_near = 0.1F;
                                push.z_far = 100.0F;
                                push.full_w = extent.width;
                                push.full_h = extent.height;
                                push.sun_color[0] = 1.2F;
                                push.sun_color[1] = 1.0F;
                                push.sun_color[2] = 0.8F;
                                push.pad0 = 0;
                                vkCmdPushConstants(ctx.cmd, fog_volume_pipeline->layout(),
                                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                                   &push);
                                vkCmdDispatch(ctx.cmd, 16 / 4, 9 / 3, 24 / 8);
                            });

        // Pass 1b (frame 0 only): lit-particle stats over the fog volume.
        if (frame == 0) {
            fg.add_compute_pass("weather_stats", {}, {},
                                [&](const render::PassContext& ctx) {
                                    // fog volume writes -> stats reads
                                    const VkBufferMemoryBarrier2 vb{
                                        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .buffer = fog_volume_buf->handle(),
                                        .offset = 0,
                                        .size = VK_WHOLE_SIZE};
                                    const VkDependencyInfo dep{
                                        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .bufferMemoryBarrierCount = 1,
                                        .pBufferMemoryBarriers = &vb};
                                    vkCmdPipelineBarrier2(ctx.cmd, &dep);
                                    vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                      weather_stats_pipeline->handle());
                                    const VkDescriptorSet set = bindless->set();
                                    vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                            weather_stats_pipeline->layout(), 0, 1,
                                                            &set, 0, nullptr);
                                    const WeatherStatsPush push{.particle_buf = 5,
                                                                .volume_buf = 4,
                                                                .stats_buf = 6,
                                                                .particle_count = drop_count,
                                                                .z_near = 0.1F,
                                                                .z_far = 100.0F,
                                                                .fog_y = fog_y,
                                                                .pad0 = 0};
                                    vkCmdPushConstants(ctx.cmd, weather_stats_pipeline->layout(),
                                                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                                       &push);
                                    vkCmdDispatch(ctx.cmd, (drop_count + 63) / 64, 1, 1);
                                });
        }

        // Pass 2: depth prepass.
        const render::Attachment depth_clear{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass("meshlet_prepass", {}, {}, depth_clear,
                             [&](const render::PassContext& ctx) {
                                 draw_ground(ctx, *prepass_pipeline);
                             });

        // Pass 3: G-Buffer.
        const std::array gbuffer_atts{
            render::Attachment{.texture = gb_normal, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_albedo, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_material, .clear = {.color = {{0, 0, 0, 0}}}},
        };
        const render::Attachment depth_load{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE};
        fg.add_graphics_pass("meshlet_gbuffer", {}, gbuffer_atts, depth_load,
                             [&](const render::PassContext& ctx) {
                                 draw_ground(ctx, *gbuffer_pipeline);
                             });

        // Pass 4: lighting.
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

        // Pass 5 (frame 0 only): fog-lit rain streaks, additive into the scene.
        if (frame == 0) {
            const render::Attachment scene_load{
                .texture = scene_color, .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                .store_op = VK_ATTACHMENT_STORE_OP_STORE};
            fg.add_graphics_pass(
                "rain_streaks", {}, {&scene_load, 1}, depth_load,
                [&](const render::PassContext& ctx) {
                    set_viewport_scissor(ctx.cmd, extent);
                    vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                      weather_pipeline->handle());
                    const VkDescriptorSet set = bindless->set();
                    vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            weather_pipeline->layout(), 0, 1, &set, 0, nullptr);
                    const WeatherPush wpush{.particle_buf = 5,
                                            .width = 0.012F,
                                            .streak_len = 0.35F,
                                            .pad0 = 0,
                                            .volume_buf = 4,
                                            .stats_buf = 6,
                                            .z_near = 0.1F,
                                            .z_far = 100.0F,
                                            .fog_y = fog_y,
                                            .intensity = 30.0F,
                                            .full_w = extent.width,
                                            .full_h = extent.height};
                    vkCmdPushConstants(ctx.cmd, weather_pipeline->layout(),
                                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                       0, sizeof(wpush), &wpush);
                    vkCmdDraw(ctx.cmd, drop_count * 6, 1, 0, 0);
                });
        }

        // Pass 6: fog apply.
        const std::array fog_reads{scene_color, depth};
        fg.add_compute_pass("fog_apply", fog_reads, {&fogged, 1},
                            [&](const render::PassContext& ctx) {
                                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                  fog_apply_pipeline->handle());
                                const VkDescriptorSet set = bindless->set();
                                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                        fog_apply_pipeline->layout(), 0, 1, &set,
                                                        0, nullptr);
                                FogApplyPush push{};
                                push.scene_tex = 4;
                                push.depth_tex = 5;
                                push.volume_buf = 4;
                                push.dst_img = 0;
                                push.z_near = 0.1F;
                                push.z_far = 100.0F;
                                push.fog_max_dist = 30.0F;
                                push.full_w = extent.width;
                                push.full_h = extent.height;
                                vkCmdPushConstants(ctx.cmd, fog_apply_pipeline->layout(),
                                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                                   &push);
                                vkCmdDispatch(ctx.cmd, (extent.width + 7) / 8,
                                              (extent.height + 7) / 8, 1);
                            });

        // Pass 7: present.
        const render::Attachment back_att{.texture = backbuffer,
                                          .clear = {.color = {{0, 0, 0, 1}}}};
        fg.add_graphics_pass(
            "present_blit", {&fogged, 1}, {&back_att, 1}, std::nullopt,
            [&](const render::PassContext& ctx) {
                set_viewport_scissor(ctx.cmd, extent);
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  present_pipeline->handle());
                const VkDescriptorSet set = bindless->set();
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        present_pipeline->layout(), 0, 1, &set, 0, nullptr);
                const std::uint32_t idx = 6;
                vkCmdPushConstants(ctx.cmd, present_pipeline->layout(),
                                   VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &idx);
                vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
            });
        fg.present(backbuffer);

        REQUIRE(fg.compile(*alloc).has_value());
        bindless->reset_buffers();
        CHECK(bindless->register_buffer(mesh_ground->meshlet_buffer(),
                                        mesh_ground->meshlet_count() * sizeof(render::GpuMeshlet)) ==
              0);
        CHECK(bindless->register_buffer(mesh_ground->vertex_buffer(),
                                        mesh_ground->vertex_count() * render::vertex_floats *
                                            sizeof(float)) == 1);
        CHECK(bindless->register_buffer(mesh_ground->vertex_indices_buffer(), VK_WHOLE_SIZE) == 2);
        CHECK(bindless->register_buffer(mesh_ground->triangle_indices_buffer(), VK_WHOLE_SIZE) == 3);
        CHECK(bindless->register_buffer(fog_volume_buf->handle(), VK_WHOLE_SIZE) == 4);
        CHECK(bindless->register_buffer(particle_buf->handle(), VK_WHOLE_SIZE) == 5);
        CHECK(bindless->register_buffer(stats_buf->handle(), VK_WHOLE_SIZE) == 6);
        bindless->reset_textures();
        CHECK(bindless->register_texture(gray_tex->view(), sampler) == 0);
        CHECK(bindless->register_texture(fg.texture_view(gb_normal), sampler) == 1);
        CHECK(bindless->register_texture(fg.texture_view(gb_albedo), sampler) == 2);
        CHECK(bindless->register_texture(fg.texture_view(gb_material), sampler) == 3);
        CHECK(bindless->register_texture(fg.texture_view(scene_color), sampler) == 4);
        CHECK(bindless->register_texture(fg.texture_view(depth), sampler) == 5);
        CHECK(bindless->register_texture(fg.texture_view(fogged), sampler) == 6);
        bindless->reset_storage_images();
        CHECK(bindless->register_storage_image(fg.texture_view(fogged)) == 0);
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

        // Snapshot this frame's fogged composite.
        const VkImage fogged_img = fg.texture_image(fogged);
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
                .image = fogged_img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                       .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
            vkCmdPipelineBarrier2(c, &dep);
            const VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {extent.width, extent.height, 1}};
            vkCmdCopyImageToBuffer(c, fogged_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback->handle(), 1, &region);
        });
        readback->invalidate();
        const std::byte* data = readback->mapped();
        REQUIRE(data != nullptr);
        snapshots[static_cast<std::size_t>(frame)].assign(data, data + readback->size());
    }

    // ---- Assertions ----
    std::uint32_t changed = 0;
    for (std::uint32_t y = 0; y < extent.height; ++y) {
        for (std::uint32_t x = 0; x < extent.width; ++x) {
            const std::size_t i = (static_cast<std::size_t>(y) * extent.width + x) * 4;
            const int d = std::abs(static_cast<int>(snapshots[0][i]) -
                                   static_cast<int>(snapshots[1][i])) +
                          std::abs(static_cast<int>(snapshots[0][i + 1]) -
                                   static_cast<int>(snapshots[1][i + 1])) +
                          std::abs(static_cast<int>(snapshots[0][i + 2]) -
                                   static_cast<int>(snapshots[1][i + 2]));
            if (d > 12) {
                ++changed;
            }
        }
    }
    MESSAGE("pixels changed by the rain draw: ", changed);
    CHECK(changed > 100);

    stats_buf->invalidate();
    const auto* stats = reinterpret_cast<const std::uint32_t*>(stats_buf->mapped());
    REQUIRE(stats != nullptr);
    const double low_avg = stats[0] > 0 ? static_cast<double>(stats[1]) /
                                              (static_cast<double>(stats[0]) * 4096.0)
                                        : 0.0;
    const double high_avg = stats[2] > 0 ? static_cast<double>(stats[3]) /
                                               (static_cast<double>(stats[2]) * 4096.0)
                                         : 0.0;
    MESSAGE("rain stats — low band: ", stats[0], " px, avg in-scatter ", low_avg,
            " | high band: ", stats[2], " px, avg ", high_avg);
    CHECK(stats[0] > 0); // drops inside the fog band
    CHECK(stats[2] > 0); // drops above it
    CHECK(low_avg > high_avg * 1.5);
    CHECK(low_avg > 1e-3); // meaningfully lit by the fog volume

    // ---- Teardown ----
    vkDeviceWaitIdle(dev->handle());
    fg.reset();
    vkDestroySampler(dev->handle(), sampler, nullptr);
    sc = {};
    vkDestroySurfaceKHR(inst->handle(), *surface, nullptr);
}
