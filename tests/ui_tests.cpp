// MSDF text + 2D HUD batching end-to-end (Plan §15): runtime MSDF atlas
// from a TTF (msdfgen) -> text layout into screen-space quads -> one
// batched UI draw (vertex-pulled quads, median-of-3 coverage with
// derivative AA) over a cleared background -> present. Headless tests
// cover atlas generation and layout; the GPU test compares a HUD frame
// against a background-only frame: the panel blends to the expected
// color, glyphs repaint the text band, and white text reaches full
// brightness inside glyph interiors.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <vector>

#include <doctest/doctest.h>

#include <vge/gpu/gpu.hpp>
#include <vge/math/math.hpp>
#include <vge/platform/window.hpp>
#include <vge/render/bindless_table.hpp>
#include <vge/render/frame_graph.hpp>
#include <vge/ui/ui.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

namespace {

const char* kFontPath = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";

[[nodiscard]] bool font_available() {
    return std::filesystem::exists(kFontPath);
}

[[nodiscard]] bool vulkan_available() {
    return gpu::Instance::create({.enable_validation = false}).has_value() && font_available();
}

void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D e) {
    const VkViewport vp{0, 0, static_cast<float>(e.width), static_cast<float>(e.height), 0, 1};
    const VkRect2D sc{{0, 0}, e};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

} // namespace

TEST_CASE("UI: MSDF atlas generation and text layout" * doctest::skip(!font_available())) {
    auto atlas = ui::build_font_atlas(kFontPath);
    REQUIRE_MESSAGE(atlas.has_value(), atlas.error());
    CHECK(atlas->width == ui::atlas_cols * ui::glyph_cell);
    CHECK(!atlas->pixels.empty());

    // Glyph 'A' has real coverage structure: inside and outside texels.
    const ui::GlyphInfo& ga = atlas->glyphs[static_cast<std::uint32_t>('A') -
                                              ui::glyph_first];
    CHECK(ga.advance > 0.4F);
    CHECK(ga.advance < 1.0F);
    CHECK(ga.plane_r > ga.plane_l);
    const std::uint32_t a_idx = static_cast<std::uint32_t>('A') - ui::glyph_first;
    const std::uint32_t cell_x = a_idx % ui::atlas_cols * ui::glyph_cell;
    const std::uint32_t cell_y = a_idx / ui::atlas_cols * ui::glyph_cell;
    auto texel = [&](std::uint32_t x, std::uint32_t y, std::uint32_t c) {
        return static_cast<int>(atlas->pixels[(
            (static_cast<std::size_t>(cell_y + y) * atlas->width + cell_x + x) * 4 + c)]);
    };
    bool any_inside = false;
    bool any_outside = false;
    for (std::uint32_t y = 0; y < ui::glyph_cell; ++y) {
        for (std::uint32_t x = 0; x < ui::glyph_cell; ++x) {
            // MSDF far-field channels disagree; the median is the metric.
            std::array v{texel(x, y, 0u), texel(x, y, 1u), texel(x, y, 2u)};
            std::sort(v.begin(), v.end());
            if (v[0] > 160) {
                any_inside = true;
            }
            if (v[1] < 60) {
                any_outside = true;
            }
        }
    }
    CHECK(any_inside);
    CHECK(any_outside);

    // Layout: two glyphs, second offset by the first's advance.
    std::vector<ui::UiQuad> quads;
    ui::layout_text(*atlas, "AV", 10.0F, 50.0F, 20.0F, quads);
    REQUIRE(quads.size() == 2);
    CHECK(quads[1].x0 - quads[0].x0 ==
          doctest::Approx(ga.advance * 20.0F).epsilon(0.05));
    CHECK(quads[0].y1 > quads[0].y0); // glyph extends below the baseline box top
}

TEST_CASE("UI: HUD panel and MSDF text over the swapchain" *
          doctest::skip(!vulkan_available())) {
    auto atlas = ui::build_font_atlas(kFontPath);
    REQUIRE(atlas.has_value());

    auto win = platform::Window::create({.title = "vge_ui_test", .width = 320, .height = 240});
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

    // ---- HUD batch: panel rect + text line ----
    std::vector<ui::UiQuad> quads;
    {
        ui::UiQuad panel;
        panel.x0 = 40; panel.y0 = 160; panel.x1 = 280; panel.y1 = 212;
        panel.uv0[0] = atlas->glyphs[0].uv0[0] + 0.001F; // solid cell, inset a hair
        panel.uv0[1] = atlas->glyphs[0].uv0[1] + 0.001F;
        panel.uv1[0] = atlas->glyphs[0].uv0[0] + 0.002F;
        panel.uv1[1] = atlas->glyphs[0].uv0[1] + 0.002F;
        panel.color[0] = 0.2F; panel.color[1] = 0.25F; panel.color[2] = 0.3F;
        panel.color[3] = 0.85F;
        quads.push_back(panel);
    }
    const std::size_t text_first = quads.size();
    ui::layout_text(*atlas, "VGE HUD 012", 50.0F, 198.0F, 22.0F, quads);
    REQUIRE(quads.size() > text_first);

    std::vector<float> quad_data(quads.size() * 12);
    for (std::size_t i = 0; i < quads.size(); ++i) {
        float* dst = quad_data.data() + i * 12;
        dst[0] = quads[i].x0; dst[1] = quads[i].y0; dst[2] = quads[i].x1; dst[3] = quads[i].y1;
        dst[4] = quads[i].uv0[0]; dst[5] = quads[i].uv0[1];
        dst[6] = quads[i].uv1[0]; dst[7] = quads[i].uv1[1];
        for (int c = 0; c < 4; ++c) {
            dst[8 + c] = quads[i].color[c];
        }
    }

    auto quad_buf = gpu::Buffer::create(*alloc, {.size = quad_data.size() * sizeof(float),
                                                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                 .host_visible = true,
                                                 .debug_name = "ui_quads"});
    REQUIRE(quad_buf.has_value());
    REQUIRE(quad_buf->write(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(quad_data.data()), quad_data.size() * sizeof(float))));

    // ---- Atlas texture upload ----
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

    auto atlas_img = gpu::Image::create(*alloc, {.width = atlas->width,
                                                 .height = atlas->height,
                                                 .format = VK_FORMAT_R8G8B8A8_UNORM,
                                                 .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                 .debug_name = "msdf_atlas"});
    REQUIRE(atlas_img.has_value());
    {
        auto staging = gpu::Buffer::create(*alloc, {.size = atlas->pixels.size(),
                                                    .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                    .host_visible = true,
                                                    .debug_name = "atlas_staging"});
        REQUIRE(staging.has_value());
        REQUIRE(staging->write(atlas->pixels));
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
                .image = atlas_img->handle(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            const VkDependencyInfo dep0{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b0};
            vkCmdPipelineBarrier2(cmd, &dep0);
            const VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {atlas->width, atlas->height, 1}};
            vkCmdCopyBufferToImage(cmd, staging->handle(), atlas_img->handle(),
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
                .image = atlas_img->handle(),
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
    auto ui_vs = load_module("ui.vert.spv");
    auto ui_fs = load_module("ui_msdf.frag.spv");
    auto fullscreen_vs = load_module("fullscreen.vert.spv");
    auto present_fs = load_module("present.frag.spv");

    const VkPushConstantRange ui_push_range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0,
        .size = 16};
    const VkPushConstantRange present_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 4};

    auto ui_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &ui_vs, .fragment = &ui_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {ui_push_range},
               .color_formats = {VK_FORMAT_R8G8B8A8_UNORM},
               .cull_mode = VK_CULL_MODE_NONE,
               .blend = gpu::BlendMode::alpha,
               .debug_name = "ui_batch"});
    REQUIRE_MESSAGE(ui_pipeline.has_value(), ui_pipeline.error().message());

    auto present_pipeline = gpu::GraphicsPipeline::create(
        *dev, {.vertex = &fullscreen_vs, .fragment = &present_fs,
               .set_layouts = {bindless->layout()},
               .push_constant_ranges = {present_push_range},
               .color_formats = {sc->format()},
               .cull_mode = VK_CULL_MODE_NONE,
               .debug_name = "present"});
    REQUIRE(present_pipeline.has_value());

    // ---- Frame loop: frame 0 with HUD, frame 1 background only ----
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

        fg.reset();
        const render::TextureHandle scene_color = fg.create_texture(
            "scene_color", {.width = extent.width, .height = extent.height,
                            .format = VK_FORMAT_R8G8B8A8_UNORM,
                            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
        const render::TextureHandle backbuffer = fg.import_texture(
            "backbuffer", sc->image(image_index), sc->image_view(image_index), sc->format(),
            extent, image_presented[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                                 : VK_IMAGE_LAYOUT_UNDEFINED);
        image_presented[image_index] = true;

        // Pass 1: background clear (dark blue-gray).
        const render::Attachment scene_clear{
            .texture = scene_color, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .clear = {.color = {{0.05F, 0.08F, 0.12F, 1.0F}}}};
        fg.add_graphics_pass("clear", {}, {&scene_clear, 1}, std::nullopt,
                             [](const render::PassContext&) {});

        // Pass 2 (frame 0 only): HUD batch.
        const render::Attachment scene_load{
            .texture = scene_color, .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE};
        if (frame == 0) {
            fg.add_graphics_pass(
                "ui_batch", {}, {&scene_load, 1}, std::nullopt,
                [&](const render::PassContext& ctx) {
                    set_viewport_scissor(ctx.cmd, extent);
                    vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                      ui_pipeline->handle());
                    const VkDescriptorSet set = bindless->set();
                    vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            ui_pipeline->layout(), 0, 1, &set, 0, nullptr);
                    const std::uint32_t push[4] = {0, extent.width, extent.height, 0};
                    vkCmdPushConstants(ctx.cmd, ui_pipeline->layout(),
                                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                       0, sizeof(push), push);
                    vkCmdDraw(ctx.cmd, static_cast<std::uint32_t>(quads.size()) * 6, 1, 0, 0);
                });
        }

        // Pass 3: present.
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
                const std::uint32_t idx = 1;
                vkCmdPushConstants(ctx.cmd, present_pipeline->layout(),
                                   VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &idx);
                vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
            });
        fg.present(backbuffer);

        REQUIRE(fg.compile(*alloc).has_value());
        bindless->reset_buffers();
        CHECK(bindless->register_buffer(quad_buf->handle(), VK_WHOLE_SIZE) == 0);
        bindless->reset_textures();
        CHECK(bindless->register_texture(atlas_img->view(), sampler) == 0);
        CHECK(bindless->register_texture(fg.texture_view(scene_color), sampler) == 1);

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
    auto px = [&](std::size_t snap, std::uint32_t x, std::uint32_t y) {
        const std::size_t i = (static_cast<std::size_t>(y) * extent.width + x) * 4;
        const auto& s = snapshots[snap];
        return std::array{static_cast<int>(s[i]), static_cast<int>(s[i + 1]),
                          static_cast<int>(s[i + 2])};
    };

    // Panel pixel away from glyphs: 0.85 * panel + 0.15 * background.
    const auto panel_px = px(0, 255, 205);
    MESSAGE("panel px: ", panel_px[0], ",", panel_px[1], ",", panel_px[2]);
    CHECK(std::abs(panel_px[0] - 45) <= 4);
    CHECK(std::abs(panel_px[1] - 57) <= 4);
    CHECK(std::abs(panel_px[2] - 70) <= 4);

    // Text band: many pixels differ from the background-only frame, and
    // glyph interiors reach full white.
    std::uint32_t changed = 0;
    int max_sum = 0;
    for (std::uint32_t y = 170; y < 205; ++y) {
        for (std::uint32_t x = 45; x < 260; ++x) {
            const auto a = px(0, x, y);
            const auto b = px(1, x, y);
            const int sa = a[0] + a[1] + a[2];
            const int sb = b[0] + b[1] + b[2];
            if (std::abs(sa - sb) > 12) {
                ++changed;
            }
            max_sum = std::max(max_sum, sa);
        }
    }
    MESSAGE("text band changed px: ", changed, " | brightest: ", max_sum);
    CHECK(changed > 100);
    CHECK(max_sum > 600); // white glyph interiors

    // ---- Teardown ----
    vkDeviceWaitIdle(dev->handle());
    fg.reset();
    vkDestroySampler(dev->handle(), sampler, nullptr);
    sc = {};
    vkDestroySurfaceKHR(inst->handle(), *surface, nullptr);
}
