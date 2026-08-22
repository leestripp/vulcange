#pragma once

// vge::render::PassTimestamps — Plan §16.1 (GPU side).
// Per-pass GPU timing via vkCmdWriteTimestamp2 around every FrameGraph pass.
// Double-buffered query pools: while frame N records into slot A, slot B's
// results (frame N-1, fence-signaled) are read back — zero pipeline stalls.
// Attach to a FrameGraph with set_timestamps(); results feed the §16.2 HUD.

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

#include <vge/gpu/device.hpp>
#include <vge/gpu/error.hpp>

namespace vulcanGE::render {

class PassTimestamps {
public:
    struct PassStat {
        std::string name;
        double ms = 0.0;
    };

    PassTimestamps(PassTimestamps&& o) noexcept;
    PassTimestamps& operator=(PassTimestamps&& o) noexcept;
    ~PassTimestamps();
    PassTimestamps(const PassTimestamps&) = delete;

    [[nodiscard]] static std::expected<PassTimestamps, gpu::Error>
    create(const gpu::Device& device, std::uint32_t max_passes = 64);

    // Frame driver (record into the current slot):
    //   begin_frame(cmd) -> [before_pass / pass body / after_pass]* -> submit
    // begin_frame also resolves the previous slot once its fence signaled.
    void begin_frame(VkCommandBuffer cmd);
    void before_pass(VkCommandBuffer cmd, std::string_view name);
    void after_pass(VkCommandBuffer cmd);

    // Per-pass timings from the last resolved frame.
    [[nodiscard]] const std::vector<PassStat>& stats() const { return stats_; }

private:
    struct Slot {
        VkQueryPool pool = VK_NULL_HANDLE;
        std::uint32_t queries = 0; // written this frame
        std::vector<std::string> names;
    };

    explicit PassTimestamps(const gpu::Device& device) : device_(&device) {}
    void destroy() noexcept;

    const gpu::Device* device_;
    std::uint32_t max_passes_ = 0;
    double ns_per_tick_ = 1.0;
    Slot slots_[2]{};
    std::uint32_t recording_ = 0; // slot being recorded
    std::uint32_t open_query_ = ~0u;
    std::vector<PassStat> stats_;
};

} // namespace vulcanGE::render
