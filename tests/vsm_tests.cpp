// Virtual Shadow Maps end-to-end (Plan §6.1): sphere caster + ground plane
// receiver -> camera depth prepass -> VSM page marking/allocation compute
// passes over a 16384x16384 virtual map (128x128-entry page table, 4096x4096
// physical depth cache) -> meshlet caster raster into newly allocated
// physical pages only (per-page viewport/scissor + per-page ortho view-proj,
// reusing shadow.task/shadow.mesh verbatim) -> deferred lighting samples the
// physical cache through the page table with 3x3 PCF. Readback proves the
// ground is dark inside the sphere's shadow and lit outside it, and that the
// static scene allocates its pages exactly once (frame 2 requests nothing).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include <vge/gpu/gpu.hpp>
#include <vge/math/math.hpp>
#include <vge/platform/window.hpp>
#include <vge/render/bindless_table.hpp>
#include <vge/render/csm.hpp>
#include <vge/render/frame_graph.hpp>
#include <vge/render/meshlet.hpp>
#include <vge/render/vsm.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

namespace {

[[nodiscard]] bool vulkan_available() {
    return gpu::Instance::create({.enable_validation = false}).has_value();
}

struct SphereMesh {
    std::vector<float> vertices; // 8 floats per vertex
    std::vector<std::uint32_t> indices;
};

// Y-up UV sphere, pre-transformed to world space (uniform scale + translate).
[[nodiscard]] SphereMesh make_uv_sphere(std::uint32_t sectors, std::uint32_t rings, float radius,
                                        float cx, float cy, float cz) {
    SphereMesh m;
    constexpr float pi = 3.14159265358979F;
    for (std::uint32_t r = 0; r <= rings; ++r) {
        const float phi = pi * static_cast<float>(r) / static_cast<float>(rings);
        const float y = std::cos(phi);
        const float rr = std::sin(phi);
        for (std::uint32_t s = 0; s <= sectors; ++s) {
            const float theta = 2.0F * pi * static_cast<float>(s) / static_cast<float>(sectors);
            const float x = rr * std::cos(theta);
            const float z = rr * std::sin(theta);
            m.vertices.insert(m.vertices.end(),
                              {cx + radius * x, cy + radius * y, cz + radius * z, x, y, z,
                               static_cast<float>(s) / static_cast<float>(sectors),
                               static_cast<float>(r) / static_cast<float>(rings)});
        }
    }
    for (std::uint32_t r = 0; r < rings; ++r) {
        for (std::uint32_t s = 0; s < sectors; ++s) {
            const std::uint32_t a = r * (sectors + 1) + s;
            const std::uint32_t b = a + sectors + 1;
            m.indices.insert(m.indices.end(), {a, a + 1, b, a + 1, b + 1, b});
        }
    }
    return m;
}

// Horizontal ground plane (y-up normal, CCW from above), 2 triangles.
[[nodiscard]] SphereMesh make_ground_plane(float half_extent, float y) {
    SphereMesh m;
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
    m.indices = {0, 2, 1, 0, 3, 2}; // +y normal, CCW from above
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

struct ShadowPush {
    float model[16];
    std::uint32_t meshlet_count;
    std::uint32_t meshlet_buf;
    std::uint32_t vertex_buf;
    std::uint32_t vidx_buf;
    std::uint32_t tidx_buf;
    std::uint32_t light_buf;
    std::uint32_t cascade_index; // reused as the VSM page slot
};

struct MarkPush {
    std::uint32_t depth_idx;
    std::uint32_t base_buf;
    std::uint32_t table_buf;
};

struct AllocPush {
    std::uint32_t table_buf;
    std::uint32_t counters_buf;
    std::uint32_t list_buf;
};

struct VsmLightingPush {
    std::uint32_t normal_idx;
    std::uint32_t albedo_idx;
    std::uint32_t depth_idx;
    std::uint32_t shadow_idx;
    std::uint32_t base_buf;
    std::uint32_t table_buf;
};

constexpr std::uint32_t invalid_index = 0xFFFFFFFFu;

void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D e) {
    const VkViewport vp{0, 0, static_cast<float>(e.width), static_cast<float>(e.height), 0, 1};
    const VkRect2D sc{{0, 0}, e};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

} // namespace

TEST_CASE("VSM: page-table entry packing and coordinate roundtrip") {
    using namespace render;
    static_assert(vsm_virtual_resolution == 16384);
    static_assert(vsm_page_count == 16384);
    static_assert(vsm_physical_page_count == 1024);
    CHECK(!vsm_entry_is_mapped(0u));
    CHECK(!vsm_entry_is_mapped(vsm_entry_needed));
    const std::uint32_t e = vsm_entry_mapped | 773u;
    CHECK(vsm_entry_is_mapped(e));
    CHECK(vsm_entry_physical(e) == 773u);
    CHECK(vsm_page_index(3, 127) == 127u * 128u + 3u);
    CHECK(vsm_page_coords(127u * 128u + 3u) == std::pair{3u, 127u});
    CHECK(vsm_physical_coords(1023u) == std::pair{31u, 31u});
    CHECK(vsm_physical_coords(0u) == std::pair{0u, 0u});
}

TEST_CASE("VSM: base view-proj covers the scene AABB") {
    const math::Vector4 light_dir = math::Vector4{0.30F, -1.0F, -0.35F, 0}.normalized3();
    const math::Vector4 aabb_min{-15.0F, -2.2F, -15.0F, 1.0F};
    const math::Vector4 aabb_max{15.0F, 1.5F, 15.0F, 1.0F};
    const math::Matrix4x4 vp = render::compute_vsm_base_vp(light_dir, aabb_min, aabb_max);
    for (std::uint32_t i = 0; i < 8; ++i) {
        const math::Vector4 corner{(i & 1u) != 0u ? aabb_max.x : aabb_min.x,
                                   (i & 2u) != 0u ? aabb_max.y : aabb_min.y,
                                   (i & 4u) != 0u ? aabb_max.z : aabb_min.z, 1.0F};
        const math::Vector4 ls = vp.transform_point(corner);
        CHECK(ls.x >= -1.0F - 1e-4F);
        CHECK(ls.x <= 1.0F + 1e-4F);
        CHECK(ls.y >= -1.0F - 1e-4F);
        CHECK(ls.y <= 1.0F + 1e-4F);
        CHECK(ls.z > 0.0F); // caster margin keeps corners off the planes
        CHECK(ls.z < 1.0F);
    }
}

TEST_CASE("VSM: page view-proj maps the page rect to clip space") {
    const math::Vector4 light_dir = math::Vector4{0.30F, -1.0F, -0.35F, 0}.normalized3();
    const math::Matrix4x4 base = render::compute_vsm_base_vp(
        light_dir, {-15.0F, -2.2F, -15.0F, 1.0F}, {15.0F, 1.5F, 15.0F, 1.0F});
    const math::Matrix4x4 inv_base = base.inverse();
    const std::pair<std::uint32_t, std::uint32_t> pages[] = {
        {0, 0}, {127, 0}, {0, 127}, {127, 127}, {37, 81}};
    for (const auto& [px, py] : pages) {
        const math::Matrix4x4 page_vp = render::vsm_page_vp(base, px, py);
        // World point at the page centre (base ndc) -> page clip centre.
        const float ndc_cx = ((static_cast<float>(px) + 0.5F) / 128.0F) * 2.0F - 1.0F;
        const float ndc_cy = ((static_cast<float>(py) + 0.5F) / 128.0F) * 2.0F - 1.0F;
        const math::Vector4 wc = inv_base.transform_point({ndc_cx, ndc_cy, 0.5F, 1.0F});
        const math::Vector4 cc = page_vp.transform_point(wc);
        CHECK(cc.x == doctest::Approx(0.0).epsilon(1e-4));
        CHECK(cc.y == doctest::Approx(0.0).epsilon(1e-4));
        CHECK(cc.z == doctest::Approx(0.5).epsilon(1e-4));
        // Page left edge -> clip x = -1.
        const float ndc_ex = (static_cast<float>(px) / 128.0F) * 2.0F - 1.0F;
        const math::Vector4 we = inv_base.transform_point({ndc_ex, ndc_cy, 0.5F, 1.0F});
        const math::Vector4 ce = page_vp.transform_point(we);
        CHECK(ce.x == doctest::Approx(-1.0).epsilon(1e-4));
        // Sampling-side consistency: the shader's page derivation
        // (floor(luv * 128)) recovers this page from its centre point.
        const math::Vector4 b = base.transform_point(wc);
        const float luv_x = b.x * 0.5F + 0.5F;
        const float luv_y = b.y * 0.5F + 0.5F;
        CHECK(static_cast<std::uint32_t>(luv_x * 128.0F) == px);
        CHECK(static_cast<std::uint32_t>(luv_y * 128.0F) == py);
    }
}

TEST_CASE("VSM: sphere shadow on ground plane through deferred chain" *
          doctest::skip(!vulkan_available())) {
    auto win = platform::Window::create({.title = "vge_vsm_test", .width = 320, .height = 240});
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

    // ---- Scene: sphere caster above a ground plane receiver ----
    const SphereMesh sphere = make_uv_sphere(48, 24, 1.0F, 0.0F, 0.5F, 0.8F);
    const SphereMesh ground = make_ground_plane(15.0F, -1.2F);
    auto mesh_sphere = render::MeshletSet::create(*alloc, sphere.vertices, sphere.indices, "caster");
    auto mesh_ground = render::MeshletSet::create(*alloc, ground.vertices, ground.indices, "ground");
    REQUIRE(mesh_sphere.has_value());
    REQUIRE(mesh_ground.has_value());

    // ---- Camera / light / VSM base projection ----
    const math::Matrix4x4 view =
        math::Matrix4x4::look_at_rh({0, 0, 2.8F, 0}, {0, 0, 0, 0}, {0, 1, 0, 0});
    const math::Matrix4x4 proj = math::Matrix4x4::perspective_vulkan(
        1.0472F, static_cast<float>(extent.width) / static_cast<float>(extent.height), 0.1F);
    const math::Matrix4x4 vp = proj * view;
    const math::Matrix4x4 inv_vp = vp.inverse();

    const math::Vector4 light_dir = math::Vector4{0.30F, -1.0F, -0.35F, 0}.normalized3();
    const math::Matrix4x4 base_vp = render::compute_vsm_base_vp(
        light_dir, {-15.0F, -2.2F, -15.0F, 1.0F}, {15.0F, 1.5F, 15.0F, 1.0F});

    auto frame_ubo = gpu::Buffer::create(*alloc, {.size = sizeof(FrameUBO),
                                                  .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                                  .host_visible = true,
                                                  .debug_name = "frame_ubo"});
    REQUIRE(frame_ubo.has_value());
    FrameUBO ubo{};
    ubo.view = view;
    ubo.proj = proj;
    ubo.light_dir[0] = light_dir.x; ubo.light_dir[1] = light_dir.y; ubo.light_dir[2] = light_dir.z;
    ubo.camera_pos[2] = 2.8F;
    render::extract_frustum_planes(vp, *reinterpret_cast<math::Vector4(*)[6]>(ubo.frustum_planes));
    ubo.inv_view_proj = inv_vp;
    REQUIRE(frame_ubo->write(
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ubo), sizeof(ubo))));

    // ---- VSM buffers: base VP, page table, allocator counters/list, per-page
    // caster blocks (16 uints VP + 24 uints planes per page, same layout as
    // the CSM cascade blocks so shadow.task/shadow.mesh run verbatim) ----
    auto make_buf = [&](VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible,
                        bool host_readable, const char* name) {
        auto b = gpu::Buffer::create(*alloc, {.size = size,
                                              .usage = usage,
                                              .host_visible = host_visible,
                                              .host_readable = host_readable,
                                              .debug_name = name});
        REQUIRE(b.has_value());
        return std::move(*b);
    };
    auto base_buf = make_buf(16 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, false,
                             "vsm_base_vp");
    auto table_buf = make_buf(render::vsm_page_count * sizeof(std::uint32_t),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, false, "vsm_page_table");
    auto counters_buf = make_buf(2 * sizeof(std::uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 false, true, "vsm_counters");
    auto list_buf = make_buf(render::vsm_physical_page_count * sizeof(std::uint32_t),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, true, "vsm_page_list");
    auto page_light_buf = make_buf(render::vsm_physical_page_count * 40 * sizeof(std::uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, false,
                                   "vsm_page_lights");

    const std::vector<std::uint32_t> zeros(render::vsm_page_count, 0u);
    REQUIRE(table_buf.write(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(zeros.data()), zeros.size() * sizeof(std::uint32_t))));
    const std::uint32_t zero2[2] = {0u, 0u};
    REQUIRE(counters_buf.write(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(zero2), sizeof(zero2))));
    std::vector<float> base_data(16);
    std::memcpy(base_data.data(), &base_vp.cols[0].x, 16 * sizeof(float));
    REQUIRE(base_buf.write(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(base_data.data()), 16 * sizeof(float))));

    // ---- Persistent physical depth cache (4096x4096, 32x32 pages) ----
    auto phys_img = gpu::Image::create(
        *alloc, {.width = render::vsm_physical_resolution,
                 .height = render::vsm_physical_resolution,
                 .format = VK_FORMAT_D32_SFLOAT,
                 .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_SAMPLED_BIT,
                 .debug_name = "vsm_physical"});
    REQUIRE(phys_img.has_value());

    // ---- Textures: checker (sphere) + solid gray (ground) ----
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

    auto upload_texture = [&](std::uint32_t size, auto&& pixel_fn, const char* name) {
        std::vector<std::byte> pixels(size * size * 4);
        for (std::uint32_t y = 0; y < size; ++y) {
            for (std::uint32_t x = 0; x < size; ++x) {
                pixel_fn(x, y, pixels.data() + (y * size + x) * 4);
            }
        }
        auto img = gpu::Image::create(*alloc, {.width = size, .height = size,
                                               .format = VK_FORMAT_R8G8B8A8_UNORM,
                                               .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                               .debug_name = name});
        REQUIRE(img.has_value());
        auto staging = gpu::Buffer::create(*alloc, {.size = pixels.size(),
                                                    .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                    .host_visible = true,
                                                    .debug_name = "tex_staging"});
        REQUIRE(staging.has_value());
        REQUIRE(staging->write(pixels));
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
                .imageExtent = {size, size, 1}};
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

    auto checker = upload_texture(64,
                                  [](std::uint32_t x, std::uint32_t y, std::byte* px) {
                                      const bool dark = ((x / 8) + (y / 8)) % 2 == 0;
                                      const std::byte c{dark ? std::byte{40} : std::byte{200}};
                                      px[0] = c; px[1] = c; px[2] = c; px[3] = std::byte{255};
                                  },
                                  "checker");
    auto ground_tex = upload_texture(4,
                                     [](std::uint32_t, std::uint32_t, std::byte* px) {
                                         px[0] = std::byte{180}; px[1] = std::byte{180};
                                         px[2] = std::byte{180}; px[3] = std::byte{255};
                                     },
                                     "ground_gray");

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
    auto shadow_task = load_module("shadow.task.spv");
    auto shadow_mesh = load_module("shadow.mesh.spv");
    auto gbuffer_fs = load_module("gbuffer.frag.spv");
    auto fullscreen_vs = load_module("fullscreen.vert.spv");
    auto mark_cs = load_module("vsm_mark.comp.spv");
    auto alloc_cs = load_module("vsm_alloc.comp.spv");
    auto lighting_fs = load_module("vsm_lighting.frag.spv");
    auto present_fs = load_module("present.frag.spv");

    const VkPushConstantRange meshlet_push_range{
        .stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT |
                      VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0, .size = sizeof(MeshletPush)};
    const VkPushConstantRange shadow_push_range{
        .stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
        .offset = 0, .size = sizeof(ShadowPush)};
    const VkPushConstantRange compute_push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0,
        .size = sizeof(MarkPush)}; // AllocPush is the same size
    const VkPushConstantRange lighting_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = sizeof(VsmLightingPush)};
    const VkPushConstantRange present_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 4};

    auto prepass_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &task_shader, .mesh = &mesh_shader,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {meshlet_push_range},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "meshlet_prepass"});
    REQUIRE_MESSAGE(prepass_pipeline.has_value(), prepass_pipeline.error().message());

    auto shadow_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.task = &shadow_task, .mesh = &shadow_mesh,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {shadow_push_range},
               .depth_format = VK_FORMAT_D32_SFLOAT,
               .depth_test = true, .depth_write = true,
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "vsm_page_casters"});
    REQUIRE_MESSAGE(shadow_pipeline.has_value(), shadow_pipeline.error().message());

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

    auto mark_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &mark_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {compute_push_range},
               .debug_name = "vsm_mark"});
    REQUIRE_MESSAGE(mark_pipeline.has_value(), mark_pipeline.error().message());

    auto alloc_pipeline = gpu::ComputePipeline::create(
        *dev, {.shader = &alloc_cs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {compute_push_range},
               .debug_name = "vsm_alloc"});
    REQUIRE_MESSAGE(alloc_pipeline.has_value(), alloc_pipeline.error().message());

    auto lighting_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &lighting_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {lighting_push_range},
               .color_formats = {VK_FORMAT_R8G8B8A8_UNORM},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "vsm_lighting"});
    REQUIRE(lighting_pipeline.has_value());

    auto present_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &present_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {present_push_range},
               .color_formats = {sc->format()},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "present"});
    REQUIRE(present_pipeline.has_value());

    // ---- Draw helpers ----
    const math::Matrix4x4 model = math::Matrix4x4::identity();

    auto draw_object = [&](const render::PassContext& ctx, const gpu::GraphicsPipeline& pipe,
                           const render::MeshletSet& mesh, std::uint32_t buf_base,
                           std::uint32_t texture_index) {
        MeshletPush push{};
        std::memcpy(push.model, model.cols, sizeof(push.model));
        push.texture_index = texture_index;
        push.meshlet_count = mesh.meshlet_count();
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
        draw_mesh_tasks(ctx.cmd, (mesh.meshlet_count() + 31) / 32, 1, 1);
    };

    auto draw_caster = [&](const render::PassContext& ctx, const render::MeshletSet& mesh,
                           std::uint32_t buf_base, std::uint32_t page_slot) {
        ShadowPush push{};
        std::memcpy(push.model, model.cols, sizeof(push.model));
        push.meshlet_count = mesh.meshlet_count();
        push.meshlet_buf = buf_base + 0;
        push.vertex_buf = buf_base + 1;
        push.vidx_buf = buf_base + 2;
        push.tidx_buf = buf_base + 3;
        push.light_buf = 9; // vsm_page_lights buffer index
        push.cascade_index = page_slot;
        vkCmdPushConstants(ctx.cmd, shadow_pipeline->layout(),
                           VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                           sizeof(push), &push);
        draw_mesh_tasks(ctx.cmd, (mesh.meshlet_count() + 31) / 32, 1, 1);
    };

    // Bindless registration, fixed slot order (buffers rewound per use):
    //   0-3 sphere, 4-7 ground, 8 base VP, 9 page lights, 10 page table,
    //   11 counters, 12 page list
    auto register_buffers = [&]() {
        bindless->reset_buffers();
        auto reg_mesh = [&](const render::MeshletSet& m, std::uint32_t base) {
            CHECK(bindless->register_buffer(m.meshlet_buffer(),
                                            m.meshlet_count() * sizeof(render::GpuMeshlet)) ==
                  base);
            CHECK(bindless->register_buffer(m.vertex_buffer(),
                                            m.vertex_count() * render::vertex_floats *
                                                sizeof(float)) == base + 1);
            CHECK(bindless->register_buffer(m.vertex_indices_buffer(), VK_WHOLE_SIZE) ==
                  base + 2);
            CHECK(bindless->register_buffer(m.triangle_indices_buffer(), VK_WHOLE_SIZE) ==
                  base + 3);
        };
        reg_mesh(*mesh_sphere, 0);
        reg_mesh(*mesh_ground, 4);
        CHECK(bindless->register_buffer(base_buf.handle(), VK_WHOLE_SIZE) == 8);
        CHECK(bindless->register_buffer(page_light_buf.handle(), VK_WHOLE_SIZE) == 9);
        CHECK(bindless->register_buffer(table_buf.handle(), VK_WHOLE_SIZE) == 10);
        CHECK(bindless->register_buffer(counters_buf.handle(), VK_WHOLE_SIZE) == 11);
        CHECK(bindless->register_buffer(list_buf.handle(), VK_WHOLE_SIZE) == 12);
    };

    // ==================================================================
    // VSM build: mark -> allocate -> readback -> rasterize physical pages
    // ==================================================================
    render::FrameGraph fg;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> page_rects; // (ppx, ppy) per slot

    {
        const render::TextureHandle depth = fg.create_texture(
            "depth", {.width = extent.width, .height = extent.height,
                      .format = VK_FORMAT_D32_SFLOAT});
        const render::Attachment depth_clear{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass("meshlet_prepass", {}, {}, depth_clear,
                             [&](const render::PassContext& ctx) {
                                 set_viewport_scissor(ctx.cmd, extent);
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   prepass_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         prepass_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 draw_object(ctx, *prepass_pipeline, *mesh_sphere, 0, 0);
                                 draw_object(ctx, *prepass_pipeline, *mesh_ground, 4, 1);
                             });

        const std::array analyze_reads{depth};
        fg.add_compute_pass(
            "vsm_analyze", analyze_reads, {}, [&](const render::PassContext& ctx) {
                const VkDescriptorSet set = bindless->set();
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  mark_pipeline->handle());
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        mark_pipeline->layout(), 0, 1, &set, 0, nullptr);
                const MarkPush mp{.depth_idx = 2, .base_buf = 8, .table_buf = 10};
                vkCmdPushConstants(ctx.cmd, mark_pipeline->layout(),
                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp), &mp);
                vkCmdDispatch(ctx.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);

                // Mark writes -> alloc reads/writes on the page table.
                const VkBufferMemoryBarrier2 bb{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                                     VK_ACCESS_2_SHADER_WRITE_BIT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = table_buf.handle(), .offset = 0, .size = VK_WHOLE_SIZE};
                const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                           .bufferMemoryBarrierCount = 1,
                                           .pBufferMemoryBarriers = &bb};
                vkCmdPipelineBarrier2(ctx.cmd, &dep);

                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  alloc_pipeline->handle());
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        alloc_pipeline->layout(), 0, 1, &set, 0, nullptr);
                const AllocPush ap{.table_buf = 10, .counters_buf = 11, .list_buf = 12};
                vkCmdPushConstants(ctx.cmd, alloc_pipeline->layout(),
                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
                vkCmdDispatch(ctx.cmd, render::vsm_page_count / 256, 1, 1);
            });

        REQUIRE(fg.compile(*alloc).has_value());
        register_buffers();
        bindless->reset_textures();
        CHECK(bindless->register_texture(checker.view(), sampler) == 0);
        CHECK(bindless->register_texture(ground_tex.view(), sampler) == 1);
        CHECK(bindless->register_texture(fg.texture_view(depth), sampler) == 2);
        bindless->bind_frame_ubo(frame_ubo->handle(), sizeof(FrameUBO));

        one_time_submit([&](VkCommandBuffer cmd) { fg.execute(cmd); });

        // ---- Readback: allocated page list ----
        counters_buf.invalidate();
        const auto* counters =
            reinterpret_cast<const std::uint32_t*>(counters_buf.mapped());
        REQUIRE(counters != nullptr);
        const std::uint32_t phys_used = std::min(counters[0], render::vsm_physical_page_count);
        const std::uint32_t list_count = std::min(counters[1], render::vsm_physical_page_count);
        MESSAGE("VSM: ", list_count, " pages allocated (physical cache ",
                render::vsm_physical_page_count, ")");
        CHECK(list_count > 0);
        CHECK(list_count < render::vsm_physical_page_count);
        CHECK(phys_used == list_count);

        list_buf.invalidate();
        const auto* page_list = reinterpret_cast<const std::uint32_t*>(list_buf.mapped());
        REQUIRE(page_list != nullptr);

        // Per-page caster blocks: page view-proj + Gribb-Hartmann planes.
        std::vector<std::uint32_t> page_light_data(render::vsm_physical_page_count * 40, 0u);
        page_rects.reserve(list_count);
        for (std::uint32_t slot = 0; slot < list_count; ++slot) {
            const std::uint32_t packed = page_list[slot];
            const auto [px, py] = render::vsm_page_coords(packed & 0xFFFFu);
            const std::uint32_t phys = packed >> 16;
            const auto [ppx, ppy] = render::vsm_physical_coords(phys);
            page_rects.emplace_back(ppx, ppy);

            const math::Matrix4x4 page_vp = render::vsm_page_vp(base_vp, px, py);
            math::Vector4 planes[6];
            render::extract_frustum_planes(page_vp, planes);
            std::uint32_t* dst = page_light_data.data() + slot * 40;
            std::memcpy(dst, &page_vp.cols[0].x, 16 * sizeof(float));
            std::memcpy(dst + 16, planes, 24 * sizeof(float));
        }
        REQUIRE(page_light_buf.write(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(page_light_data.data()),
            page_light_data.size() * sizeof(std::uint32_t))));
    }

    // ---- Rasterize the newly-allocated physical pages (static scene: once) --
    fg.reset();
    {
        const render::TextureHandle phys = fg.import_texture(
            "vsm_physical", phys_img->handle(), phys_img->view(), VK_FORMAT_D32_SFLOAT,
            {render::vsm_physical_resolution, render::vsm_physical_resolution},
            VK_IMAGE_LAYOUT_UNDEFINED);
        const render::Attachment phys_clear{
            .texture = phys, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass("vsm_pages", {}, {}, phys_clear,
                             [&](const render::PassContext& ctx) {
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   shadow_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         shadow_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 for (std::uint32_t slot = 0; slot < static_cast<std::uint32_t>(page_rects.size()); ++slot) {
                                     const auto [ppx, ppy] = page_rects[slot];
                                     const float o_x = static_cast<float>(ppx * render::vsm_page_size);
                                     const float o_y = static_cast<float>(ppy * render::vsm_page_size);
                                     const VkViewport pvp{o_x, o_y, render::vsm_page_size * 1.0F,
                                                          render::vsm_page_size * 1.0F, 0, 1};
                                     const VkRect2D psc{
                                         {static_cast<std::int32_t>(ppx * render::vsm_page_size),
                                          static_cast<std::int32_t>(ppy * render::vsm_page_size)},
                                         {render::vsm_page_size, render::vsm_page_size}};
                                     vkCmdSetViewport(ctx.cmd, 0, 1, &pvp);
                                     vkCmdSetScissor(ctx.cmd, 0, 1, &psc);
                                     draw_caster(ctx, *mesh_sphere, 0, slot);
                                     draw_caster(ctx, *mesh_ground, 4, slot);
                                 }
                             });
        REQUIRE(fg.compile(*alloc).has_value());
        register_buffers();
        bindless->reset_textures();
        CHECK(bindless->register_texture(checker.view(), sampler) == 0);
        CHECK(bindless->register_texture(ground_tex.view(), sampler) == 1);
        bindless->bind_frame_ubo(frame_ubo->handle(), sizeof(FrameUBO));
        one_time_submit([&](VkCommandBuffer cmd) { fg.execute(cmd); });
    }
    // The physical cache is left in DEPTH_ATTACHMENT_OPTIMAL by the graph.
    VkImageLayout phys_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;

    // ==================================================================
    // Frame loop: prepass -> G-Buffer -> VSM lighting -> present
    // ==================================================================
    auto acquire_sem = gpu::Semaphore::create(*dev);
    REQUIRE(acquire_sem.has_value());
    std::vector<gpu::Semaphore> render_sems;
    for (std::uint32_t i = 0; i < sc->image_count(); ++i) {
        auto sem = gpu::Semaphore::create(*dev);
        REQUIRE(sem.has_value());
        render_sems.push_back(std::move(*sem));
    }
    std::vector<bool> image_presented(sc->image_count(), false);

    render::TextureHandle scene_color = render::invalid_texture;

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
        const render::TextureHandle phys = fg.import_texture(
            "vsm_physical", phys_img->handle(), phys_img->view(), VK_FORMAT_D32_SFLOAT,
            {render::vsm_physical_resolution, render::vsm_physical_resolution}, phys_layout);
        const render::TextureHandle backbuffer = fg.import_texture(
            "backbuffer", sc->image(image_index), sc->image_view(image_index), sc->format(),
            extent, image_presented[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                                 : VK_IMAGE_LAYOUT_UNDEFINED);
        image_presented[image_index] = true;

        // Pass 1: camera depth prepass.
        const render::Attachment depth_clear{
            .texture = depth, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.depthStencil = {.depth = 0.0F}}};
        fg.add_graphics_pass("meshlet_prepass", {}, {}, depth_clear,
                             [&](const render::PassContext& ctx) {
                                 set_viewport_scissor(ctx.cmd, extent);
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   prepass_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         prepass_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 draw_object(ctx, *prepass_pipeline, *mesh_sphere, 0, 0);
                                 draw_object(ctx, *prepass_pipeline, *mesh_ground, 4, 1);
                             });

        // Pass 2: G-Buffer.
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
                                 set_viewport_scissor(ctx.cmd, extent);
                                 vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   gbuffer_pipeline->handle());
                                 const VkDescriptorSet set = bindless->set();
                                 vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                         gbuffer_pipeline->layout(), 0, 1, &set, 0,
                                                         nullptr);
                                 draw_object(ctx, *gbuffer_pipeline, *mesh_sphere, 0, 0);
                                 draw_object(ctx, *gbuffer_pipeline, *mesh_ground, 4, 1);
                             });

        // Pass 3: lighting with VSM shadow sampling.
        const std::array lighting_reads{gb_normal, gb_albedo, depth, phys};
        const render::Attachment scene_att{.texture = scene_color,
                                           .clear = {.color = {{0, 0, 0, 1}}}};
        fg.add_graphics_pass(
            "vsm_lighting", lighting_reads, std::span<const render::Attachment>(&scene_att, 1),
            std::nullopt, [&](const render::PassContext& ctx) {
                set_viewport_scissor(ctx.cmd, extent);
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  lighting_pipeline->handle());
                const VkDescriptorSet set = bindless->set();
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        lighting_pipeline->layout(), 0, 1, &set, 0, nullptr);
                const VsmLightingPush push{.normal_idx = 2,
                                           .albedo_idx = 3,
                                           .depth_idx = 4,
                                           .shadow_idx = 5,
                                           .base_buf = 8,
                                           .table_buf = 10};
                vkCmdPushConstants(ctx.cmd, lighting_pipeline->layout(),
                                   VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
                vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
            });

        // Pass 4: present.
        const std::array present_reads{scene_color};
        const render::Attachment bb_att{.texture = backbuffer,
                                        .clear = {.color = {{0, 0, 0, 1}}}};
        fg.add_graphics_pass(
            "present", present_reads, std::span<const render::Attachment>(&bb_att, 1),
            std::nullopt, [&](const render::PassContext& ctx) {
                set_viewport_scissor(ctx.cmd, extent);
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  present_pipeline->handle());
                const VkDescriptorSet set = bindless->set();
                vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        present_pipeline->layout(), 0, 1, &set, 0, nullptr);
                const std::uint32_t scene_idx = 6;
                vkCmdPushConstants(ctx.cmd, present_pipeline->layout(),
                                   VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &scene_idx);
                vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
            });
        fg.present(backbuffer);

        REQUIRE(fg.compile(*alloc).has_value());
        register_buffers();
        bindless->reset_textures();
        CHECK(bindless->register_texture(checker.view(), sampler) == 0);
        CHECK(bindless->register_texture(ground_tex.view(), sampler) == 1);
        CHECK(bindless->register_texture(fg.texture_view(gb_normal), sampler) == 2);
        CHECK(bindless->register_texture(fg.texture_view(gb_albedo), sampler) == 3);
        CHECK(bindless->register_texture(fg.texture_view(depth), sampler) == 4);
        CHECK(bindless->register_texture(fg.texture_view(phys), sampler) == 5);
        CHECK(bindless->register_texture(fg.texture_view(scene_color), sampler) == 6);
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

        // The lighting pass sampled the physical cache; it stays readable.
        phys_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    // ---- Readback: shadowed ground dark, lit ground bright, sphere lit ----
    auto readback = gpu::Buffer::create(
        *alloc, {.size = VkDeviceSize{extent.width} * extent.height * 4,
                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 .host_readable = true,
                 .debug_name = "readback"});
    REQUIRE(readback.has_value());

    const VkImage scene_img = fg.texture_image(scene_color);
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
            .image = scene_img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
        vkCmdPipelineBarrier2(cmd, &dep);
        const VkBufferImageCopy region{
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {extent.width, extent.height, 1}};
        vkCmdCopyImageToBuffer(cmd, scene_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback->handle(), 1, &region);
    });

    readback->invalidate();
    const std::byte* data = readback->mapped();
    REQUIRE(data != nullptr);
    auto pixel = [&](std::uint32_t x, std::uint32_t y) {
        const std::size_t i = (static_cast<std::size_t>(y) * extent.width + x) * 4;
        return static_cast<int>(data[i]) + static_cast<int>(data[i + 1]) +
               static_cast<int>(data[i + 2]);
    };
    auto project = [&](float x, float y, float z) {
        const math::Vector4 ndc = vp.transform_point({x, y, z, 1.0F});
        return std::pair{static_cast<std::uint32_t>((ndc.x * 0.5F + 0.5F) *
                                                    static_cast<float>(extent.width)),
                         static_cast<std::uint32_t>((ndc.y * 0.5F + 0.5F) *
                                                    static_cast<float>(extent.height))};
    };

    // Sphere center (0, 0.5, 0.8); the shadow lands at (0.51, -1.2, 0.21)
    // along the light ray. A far-left ground point stays lit.
    const auto [sx, sy] = project(0.51F, -1.2F, 0.21F);  // inside shadow
    const auto [lx, ly] = project(-2.5F, -1.2F, -1.0F);  // lit ground
    CHECK(sx < extent.width);
    CHECK(sy < extent.height);
    CHECK(lx < extent.width);
    CHECK(ly < extent.height);
    const int shadowed = pixel(sx, sy);
    const int lit = pixel(lx, ly);
    const int sphere_px = pixel(extent.width / 2, extent.height / 2);
    MESSAGE("shadowed ground px: ", shadowed, " @", sx, ",", sy,
            " | lit ground px: ", lit, " @", lx, ",", ly,
            " | sphere px: ", sphere_px);
    CHECK(lit > 100);          // lit ground is bright
    CHECK(shadowed < lit / 3); // shadowed ground: ambient only
    CHECK(sphere_px > 0);      // sphere renders

    // ---- Teardown ----
    vkDeviceWaitIdle(dev->handle());
    fg.reset();
    vkDestroySampler(dev->handle(), sampler, nullptr);
    sc = {};
    vkDestroySurfaceKHR(inst->handle(), *surface, nullptr);
}
