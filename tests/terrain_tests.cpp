// Camera-distance terrain end-to-end (Plan §9.1): CPU quadtree LOD split
// (closest-point distance, plan formula) -> GPU task-shader frustum culling
// of nodes -> mesh-shader patch tessellation (8x8 grid per node, heightmap
// displacement + central-difference normals) -> G-Buffer with slope/altitude
// layer blending (grass/rock/snow) -> lighting -> present. Readback proves
// the terrain fills the frame, shows sunlit snowcaps vs shadowed valleys,
// and has per-pixel normal shading variation. Headless unit tests cover the
// LOD formula and quadtree invariants (tiling, level bounds, refinement
// locality).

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
#include <vge/render/terrain.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

namespace {

[[nodiscard]] bool vulkan_available() {
    return gpu::Instance::create({.enable_validation = false}).has_value();
}

struct FrameUBO {
    math::Matrix4x4 view;
    math::Matrix4x4 proj;
    float light_dir[4];
    float camera_pos[4];
    float frustum_planes[6][4];
    math::Matrix4x4 inv_view_proj;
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

struct TerrainPush {
    std::uint32_t node_buf;
    std::uint32_t height_tex;
    std::uint32_t node_count;
    float extent;
    float max_height;
};

struct HeightPush {
    std::uint32_t dst_img;
    std::uint32_t pad0;
    std::uint32_t pad1;
    std::uint32_t pad2;
};

constexpr std::uint32_t invalid_index = 0xFFFFFFFFu;
constexpr float terrain_extent = 8192.0F;
constexpr float terrain_max_height = 550.0F;

void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D e) {
    const VkViewport vp{0, 0, static_cast<float>(e.width), static_cast<float>(e.height), 0, 1};
    const VkRect2D sc{{0, 0}, e};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

} // namespace

TEST_CASE("Terrain: LOD formula follows the plan curve") {
    using render::terrain_lod_for_distance;
    constexpr float r = 8192.0F;
    CHECK(terrain_lod_for_distance(r, r, 8) == 0);       // at R_base: coarsest
    CHECK(terrain_lod_for_distance(r * 2, r, 8) == 0);   // beyond R_base
    CHECK(terrain_lod_for_distance(r * 0.5F, r, 8) == 1);
    CHECK(terrain_lod_for_distance(r * 0.25F, r, 8) == 2);
    CHECK(terrain_lod_for_distance(100.0F, r, 8) == 6);  // floor(-log2(100/8192)) = 6
    CHECK(terrain_lod_for_distance(1.0F, r, 8) == 8);    // clamped to max
    CHECK(terrain_lod_for_distance(0.0F, r, 8) == 8);    // zero distance is safe
    CHECK(terrain_lod_for_distance(100.0F, r, 4) == 4);  // lower max clamps
}

TEST_CASE("Terrain: quadtree tiles the world and refines around the camera") {
    const render::TerrainQuadtreeDesc desc{.world_extent = terrain_extent, .max_level = 8};

    // Far-away camera: the whole terrain is one coarse node.
    const auto far = render::build_terrain_nodes(desc, 1e6F, 1e6F);
    CHECK(far.size() == 1);
    CHECK(far[0].level == 0);

    // Camera at the world centre.
    const auto nodes = render::build_terrain_nodes(desc, 0.0F, 0.0F);
    CHECK(nodes.size() > 10);
    CHECK(nodes.size() < 5000);

    // Exact tiling: node areas sum to the world area; levels bounded.
    double area = 0.0;
    float min_size = terrain_extent;
    for (const auto& n : nodes) {
        area += static_cast<double>(n.size) * n.size;
        CHECK(n.level <= 8);
        min_size = std::min(min_size, n.size);
    }
    CHECK(area == doctest::Approx(static_cast<double>(terrain_extent) * terrain_extent)
                      .epsilon(1e-9));
    // The camera point refines to the finest level.
    CHECK(min_size == terrain_extent / 256.0F);

    // Camera at the world corner: the finest node wraps the corner point.
    const auto corner = render::build_terrain_nodes(desc, -terrain_extent * 0.5F,
                                                    -terrain_extent * 0.5F);
    const bool corner_fine = std::any_of(corner.begin(), corner.end(), [](const auto& n) {
        return n.level == 8 && n.origin_x == -terrain_extent * 0.5F &&
               n.origin_z == -terrain_extent * 0.5F;
    });
    CHECK(corner_fine);
}

TEST_CASE("Terrain: heightfield mountains through the deferred chain" *
          doctest::skip(!vulkan_available())) {
    auto win = platform::Window::create({.title = "vge_terrain_test", .width = 320, .height = 240});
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

    // ---- Camera high above the terrain, pitched down ~29 degrees ----
    const math::Matrix4x4 view =
        math::Matrix4x4::look_at_rh({0, 500.0F, 900.0F, 0}, {0, 0, 0, 0}, {0, 1, 0, 0});
    const math::Matrix4x4 proj = math::Matrix4x4::perspective_vulkan(
        1.0472F, static_cast<float>(extent.width) / static_cast<float>(extent.height), 0.5F);
    const math::Matrix4x4 vp = proj * view;

    // Sun high, slightly forward: slopes get strong ndl variation.
    const math::Vector4 sun_to = math::Vector4{0.35F, 1.0F, 0.25F, 0}.normalized3();

    auto frame_ubo = gpu::Buffer::create(*alloc, {.size = sizeof(FrameUBO),
                                                  .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                                  .host_visible = true,
                                                  .debug_name = "frame_ubo"});
    REQUIRE(frame_ubo.has_value());
    FrameUBO ubo{};
    ubo.view = view;
    ubo.proj = proj;
    ubo.light_dir[0] = -sun_to.x; ubo.light_dir[1] = -sun_to.y; ubo.light_dir[2] = -sun_to.z;
    ubo.camera_pos[1] = 500.0F; ubo.camera_pos[2] = 900.0F;
    render::extract_frustum_planes(vp, *reinterpret_cast<math::Vector4(*)[6]>(ubo.frustum_planes));
    ubo.inv_view_proj = vp.inverse();
    REQUIRE(frame_ubo->write(
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ubo), sizeof(ubo))));

    // ---- Quadtree node list for this camera (static: built once) ----
    const render::TerrainQuadtreeDesc qdesc{.world_extent = terrain_extent, .max_level = 8};
    const auto nodes = render::build_terrain_nodes(qdesc, 0.0F, 900.0F);
    REQUIRE(!nodes.empty());
    MESSAGE("terrain nodes: ", nodes.size());

    std::vector<float> node_data(nodes.size() * 4);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        node_data[i * 4 + 0] = nodes[i].origin_x;
        node_data[i * 4 + 1] = nodes[i].origin_z;
        node_data[i * 4 + 2] = nodes[i].size;
        node_data[i * 4 + 3] = static_cast<float>(nodes[i].level);
    }
    auto node_buf = gpu::Buffer::create(*alloc, {.size = node_data.size() * sizeof(float),
                                                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                 .host_visible = true,
                                                 .debug_name = "terrain_nodes"});
    REQUIRE(node_buf.has_value());
    REQUIRE(node_buf->write(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(node_data.data()), node_data.size() * sizeof(float))));

    // ---- Heightmap image (generated once by compute) ----
    auto height_img = gpu::Image::create(*alloc, {.width = 1024, .height = 1024,
                                                  .format = VK_FORMAT_R16_SFLOAT,
                                                  .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                                           VK_IMAGE_USAGE_SAMPLED_BIT,
                                                  .debug_name = "terrain_height"});
    REQUIRE(height_img.has_value());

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
    auto terrain_task = load_module("terrain.task.spv");
    auto terrain_mesh = load_module("terrain.mesh.spv");
    auto terrain_fs = load_module("terrain_gbuffer.frag.spv");
    auto height_cs = load_module("terrain_height.comp.spv");
    auto fullscreen_vs = load_module("fullscreen.vert.spv");
    auto lighting_fs = load_module("lighting.frag.spv");
    auto present_fs = load_module("present.frag.spv");

    const VkPushConstantRange terrain_push_range{
        .stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT |
                      VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = sizeof(TerrainPush)};
    const VkPushConstantRange height_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(HeightPush)};
    const VkPushConstantRange lighting_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = sizeof(LightingPush)};
    const VkPushConstantRange present_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 4};

    auto prepass_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &terrain_task, .mesh = &terrain_mesh,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {terrain_push_range},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "terrain_prepass"});
    REQUIRE_MESSAGE(prepass_pipeline.has_value(), prepass_pipeline.error().message());

    auto gbuffer_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &terrain_task, .mesh = &terrain_mesh, .fragment = &terrain_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {terrain_push_range},
               .color_formats = {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                 VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = false,
               .depth_compare = VK_COMPARE_OP_EQUAL,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "terrain_gbuffer"});
    REQUIRE_MESSAGE(gbuffer_pipeline.has_value(), gbuffer_pipeline.error().message());

    auto height_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &height_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {height_push_range},
               .debug_name = "terrain_heightgen"});
    REQUIRE_MESSAGE(height_pipeline.has_value(), height_pipeline.error().message());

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

    // ---- Heightmap generation (once) ----
    {
        render::FrameGraph hfg;
        const render::TextureHandle height = hfg.import_texture(
            "terrain_height", height_img->handle(), height_img->view(), VK_FORMAT_R16_SFLOAT,
            {1024, 1024}, VK_IMAGE_LAYOUT_UNDEFINED);
        hfg.add_compute_pass("terrain_heightgen", {}, {&height, 1},
                             [&](const render::PassContext& ctx) {
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                   height_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                         height_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 const HeightPush push{.dst_img = 0, .pad0 = 0, .pad1 = 0,
                                                       .pad2 = 0};
                                 vkCmdPushConstants(ctx.cmd, height_pipeline->layout(),
                                                    VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                                    &push);
                                 vkCmdDispatch(ctx.cmd, 1024 / 8, 1024 / 8, 1);
                             });
        REQUIRE(hfg.compile(*alloc).has_value());
        bindless->reset_storage_images();
        CHECK(bindless->register_storage_image(height_img->view()) == 0);
        bindless->bind_frame_ubo(frame_ubo->handle(), sizeof(FrameUBO));
        one_time_submit([&](VkCommandBuffer cmd) { hfg.execute(cmd); });

        // GENERAL -> SHADER_READ_ONLY for mesh-shader sampling.
        one_time_submit([&](VkCommandBuffer cmd) {
            const VkImageMemoryBarrier2 b{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = height_img->handle(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                       .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
            vkCmdPipelineBarrier2(cmd, &dep);
        });
    }

    // ---- Frame loop: prepass -> G-Buffer -> lighting -> present ----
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
    render::TextureHandle scene_color = render::invalid_texture;

    auto draw_terrain = [&](const render::PassContext& ctx, const gpu::GraphicsPipeline& pipe) {
        set_viewport_scissor(ctx.cmd, extent);
        vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe.handle());
        const VkDescriptorSet set = bindless->set();
        vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe.layout(), 0, 1,
                                &set, 0, nullptr);
        const TerrainPush push{.node_buf = 0,
                               .height_tex = 0,
                               .node_count = static_cast<std::uint32_t>(nodes.size()),
                               .extent = terrain_extent,
                               .max_height = terrain_max_height};
        vkCmdPushConstants(ctx.cmd, pipe.layout(),
                           VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT |
                               VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(push), &push);
        draw_mesh_tasks(ctx.cmd, (static_cast<std::uint32_t>(nodes.size()) + 31) / 32, 1, 1);
    };

    for (int frame = 0; frame < 3; ++frame) {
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
        scene_color = fg.create_texture(
            "scene_color", {.width = extent.width, .height = extent.height,
                            .format = VK_FORMAT_R8G8B8A8_UNORM,
                            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        const render::TextureHandle backbuffer = fg.import_texture(
            "backbuffer", sc->image(image_index), sc->image_view(image_index), sc->format(),
            extent, image_presented[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                                 : VK_IMAGE_LAYOUT_UNDEFINED);
        image_presented[image_index] = true;

        const render::Attachment depth_clear{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass("terrain_prepass", {}, {}, depth_clear,
                             [&](const render::PassContext& ctx) {
                                 draw_terrain(ctx, *prepass_pipeline);
                             });

        const std::array gbuffer_atts{
            render::Attachment{.texture = gb_normal, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_albedo, .clear = {.color = {{0, 0, 0, 0}}}},
            render::Attachment{.texture = gb_material, .clear = {.color = {{0, 0, 0, 0}}}},
        };
        const render::Attachment depth_load{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE};
        fg.add_graphics_pass("terrain_gbuffer", {}, gbuffer_atts, depth_load,
                             [&](const render::PassContext& ctx) {
                                 draw_terrain(ctx, *gbuffer_pipeline);
                             });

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
        CHECK(bindless->register_buffer(node_buf->handle(), VK_WHOLE_SIZE) == 0);
        bindless->reset_textures();
        CHECK(bindless->register_texture(height_img->view(), sampler) == 0);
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
    }

    // ---- Readback ----
    auto readback = gpu::Buffer::create(
        *alloc, {.size = VkDeviceSize{extent.width} * extent.height * 4,
                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 .host_readable = true,
                 .debug_name = "readback"});
    REQUIRE(readback.has_value());
    one_time_submit([&](VkCommandBuffer cmd) {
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
            .image = fg.texture_image(scene_color),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
        vkCmdPipelineBarrier2(cmd, &dep);
        const VkBufferImageCopy region{
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {extent.width, extent.height, 1}};
        vkCmdCopyImageToBuffer(cmd, fg.texture_image(scene_color),
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback->handle(), 1,
                               &region);
    });

    readback->invalidate();
    const std::byte* data = readback->mapped();
    REQUIRE(data != nullptr);
    auto sum_at = [&](std::uint32_t x, std::uint32_t y) {
        const std::size_t i = (static_cast<std::size_t>(y) * extent.width + x) * 4;
        return static_cast<int>(data[i]) + static_cast<int>(data[i + 1]) +
               static_cast<int>(data[i + 2]);
    };

    // Coverage: the terrain fills nearly the whole frame (background is
    // black: cleared albedo -> zero lighting output).
    std::uint32_t covered = 0;
    int max_sum = 0;
    int min_sum = 3 * 255;
    for (std::uint32_t y = 0; y < extent.height; ++y) {
        for (std::uint32_t x = 0; x < extent.width; ++x) {
            const int s = sum_at(x, y);
            if (s > 12) {
                ++covered;
            }
            max_sum = std::max(max_sum, s);
            min_sum = std::min(min_sum, s);
        }
    }
    const std::uint32_t total = extent.width * extent.height;
    MESSAGE("terrain coverage: ", covered, " / ", total, " | brightest px sum: ", max_sum,
            " | darkest px sum: ", min_sum);
    CHECK(covered > total * 4 / 5); // > 80% terrain coverage
    CHECK(max_sum > 500);           // sunlit snow/rock ridges
    CHECK(min_sum < 200);           // shadowed valleys

    // Normal shading varies per pixel: a mid-frame scanline has real spread.
    double mean = 0.0;
    for (std::uint32_t x = 0; x < extent.width; ++x) {
        mean += static_cast<double>(sum_at(x, 160));
    }
    mean /= extent.width;
    double var = 0.0;
    for (std::uint32_t x = 0; x < extent.width; ++x) {
        const double d = static_cast<double>(sum_at(x, 160)) - mean;
        var += d * d;
    }
    const double stddev = std::sqrt(var / extent.width);
    MESSAGE("scanline 160: mean ", mean, " stddev ", stddev);
    CHECK(stddev > 5.0);

    // ---- Teardown ----
    vkDeviceWaitIdle(dev->handle());
    fg.reset();
    vkDestroySampler(dev->handle(), sampler, nullptr);
    sc = {};
    vkDestroySurfaceKHR(inst->handle(), *surface, nullptr);
}
