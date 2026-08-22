// Profiling (Plan §16.1): CPU scoped zones accumulate per-frame time with
// EMA smoothing; GPU PassTimestamps brackets FrameGraph passes and reads
// back timings a frame later without stalling (double-buffered pools).

#include <thread>

#include <doctest/doctest.h>

#include <vge/core/profiler.hpp>
#include <vge/gpu/gpu.hpp>
#include <vge/platform/window.hpp>
#include <vge/render/frame_graph.hpp>
#include <vge/render/pass_timestamps.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

TEST_CASE("Profiler: scoped zones accumulate per-frame time and EMA") {
    core::Profiler prof;
    prof.begin_frame();
    {
        auto z = prof.scope("physics");
        std::this_thread::sleep_for(1ms);
        {
            auto z2 = prof.scope("anim"); // interleaved zone
            std::this_thread::sleep_for(1ms);
        }
        auto z3 = prof.scope("physics"); // same name re-accumulates
        std::this_thread::sleep_for(1ms);
    }
    prof.end_frame();

    REQUIRE(prof.zones().size() == 2);
    CHECK(prof.zones()[0].name == "physics");
    CHECK(prof.zones()[0].calls == 2);
    CHECK(prof.zones()[0].ms_last >= 1.5); // ~2 ms across both scopes
    CHECK(prof.zones()[0].ms_ema > 0.0);
    CHECK(prof.zones()[1].name == "anim");
    CHECK(prof.zones()[1].calls == 1);

    // Next frame: accumulators reset, EMA decays toward the new measurement.
    prof.begin_frame();
    CHECK(prof.zones()[0].calls == 2); // stats persist until end_frame
    prof.end_frame();
    CHECK(prof.zones()[0].calls == 0);
    CHECK(prof.zones()[0].ms_last == 0.0);
    CHECK(prof.zones()[0].ms_ema < 1.0);
}

namespace {

[[nodiscard]] bool vulkan_available() {
    return gpu::Instance::create({.enable_validation = false}).has_value();
}

} // namespace

TEST_CASE("PassTimestamps: per-pass GPU timings resolve a frame later" *
          doctest::skip(!vulkan_available())) {
    auto win = platform::Window::create({.title = "vge_ts_test", .width = 64, .height = 64});
    REQUIRE(win.has_value());
    auto exts = platform::Window::required_instance_extensions();
    REQUIRE(exts.has_value());
    auto inst = gpu::Instance::create({.required_extensions = *exts});
    REQUIRE(inst.has_value());
    auto surface = win->create_surface(inst->handle());
    REQUIRE(surface.has_value());
    auto dev = gpu::Device::create(*inst, {.surface = *surface});
    REQUIRE(dev.has_value());
    auto alloc = gpu::Allocator::create(*inst, *dev);
    REQUIRE(alloc.has_value());

    auto ts = render::PassTimestamps::create(*dev, 16);
    REQUIRE(ts.has_value());

    auto pool = gpu::CommandPool::create(*dev, dev->info().queues.graphics);
    REQUIRE(pool.has_value());
    auto fence = gpu::Fence::create(*dev);
    REQUIRE(fence.has_value());

    render::FrameGraph fg;
    fg.set_timestamps(&*ts);

    // Two frames of two trivial compute passes each; stats for frame N
    // resolve at frame N+1's begin_frame (fence already waited).
    for (int frame = 0; frame < 2; ++frame) {
        fg.reset();
        fg.add_compute_pass("pass_a", {}, {}, [](const render::PassContext&) {});
        fg.add_compute_pass("pass_b", {}, {}, [](const render::PassContext&) {});
        REQUIRE(fg.compile(*alloc).has_value());

        pool->reset();
        auto cmd = pool->allocate();
        const VkCommandBufferBeginInfo begin_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vkBeginCommandBuffer(*cmd, &begin_ci);
        ts->begin_frame(*cmd);
        fg.execute(*cmd);
        vkEndCommandBuffer(*cmd);
        const VkCommandBufferSubmitInfo cmd_si{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = *cmd};
        const VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                                   .commandBufferInfoCount = 1,
                                   .pCommandBufferInfos = &cmd_si};
        vkQueueSubmit2(dev->graphics_queue(), 1, &submit, fence->handle());
        REQUIRE(fence->wait(5s));
        fence->reset();
    }

    // The frame-1 timings resolved during frame 2's begin_frame.
    const auto& stats = ts->stats();
    REQUIRE(stats.size() == 2);
    CHECK(stats[0].name == "pass_a");
    CHECK(stats[1].name == "pass_b");
    CHECK(stats[0].ms >= 0.0);
    CHECK(stats[1].ms >= 0.0);

    fg.reset();
    fg.set_timestamps(nullptr);
    vkDeviceWaitIdle(dev->handle());
}
