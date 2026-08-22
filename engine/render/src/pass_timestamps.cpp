#include <vge/render/pass_timestamps.hpp>

#include <utility>

namespace vulcanGE::render {

std::expected<PassTimestamps, gpu::Error> PassTimestamps::create(const gpu::Device& device,
                                                                 std::uint32_t max_passes) {
    PassTimestamps ts(device);
    ts.max_passes_ = max_passes;
    ts.ns_per_tick_ = static_cast<double>(device.info().limits.timestampPeriod);
    for (auto& slot : ts.slots_) {
        const VkQueryPoolCreateInfo ci{
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2 * max_passes};
        const VkResult r = vkCreateQueryPool(device.handle(), &ci, nullptr, &slot.pool);
        if (r != VK_SUCCESS) {
            ts.destroy();
            return std::unexpected(
                gpu::make_error(gpu::GpuError::sync_object_creation_failed, r,
                                "timestamp query pool"));
        }
    }
    return ts;
}

PassTimestamps::PassTimestamps(PassTimestamps&& o) noexcept
    : device_(std::exchange(o.device_, nullptr)),
      max_passes_(o.max_passes_),
      ns_per_tick_(o.ns_per_tick_),
      slots_{std::exchange(o.slots_[0], {}), std::exchange(o.slots_[1], {})},
      recording_(o.recording_),
      open_query_(o.open_query_),
      stats_(std::move(o.stats_)) {}

PassTimestamps& PassTimestamps::operator=(PassTimestamps&& o) noexcept {
    if (this != &o) {
        destroy();
        device_ = std::exchange(o.device_, nullptr);
        max_passes_ = o.max_passes_;
        ns_per_tick_ = o.ns_per_tick_;
        slots_[0] = std::exchange(o.slots_[0], {});
        slots_[1] = std::exchange(o.slots_[1], {});
        recording_ = o.recording_;
        open_query_ = o.open_query_;
        stats_ = std::move(o.stats_);
    }
    return *this;
}

PassTimestamps::~PassTimestamps() { destroy(); }

void PassTimestamps::destroy() noexcept {
    if (device_ == nullptr) return;
    for (auto& slot : slots_) {
        if (slot.pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_->handle(), slot.pool, nullptr);
            slot.pool = VK_NULL_HANDLE;
        }
    }
}

void PassTimestamps::begin_frame(VkCommandBuffer cmd) {
    // Flip to the other slot: the just-recorded one becomes the readback
    // source, its fence already waited by the caller's frame loop.
    recording_ ^= 1u;
    Slot& prev = slots_[recording_ ^ 1u];
    if (prev.queries > 0) {
        std::vector<std::uint64_t> raw(prev.queries);
        const VkResult r =
            vkGetQueryPoolResults(device_->handle(), prev.pool, 0, prev.queries,
                                  raw.size() * sizeof(std::uint64_t), raw.data(),
                                  sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
        if (r == VK_SUCCESS) {
            stats_.clear();
            for (std::uint32_t i = 0; i + 1 < prev.queries; i += 2) {
                const double ms =
                    static_cast<double>(raw[i + 1] - raw[i]) * ns_per_tick_ * 1e-6;
                stats_.push_back(PassStat{.name = prev.names[i / 2], .ms = ms});
            }
        }
    }

    Slot& cur = slots_[recording_];
    vkCmdResetQueryPool(cmd, cur.pool, 0, 2 * max_passes_);
    cur.queries = 0;
    cur.names.clear();
    open_query_ = ~0u;
}

void PassTimestamps::before_pass(VkCommandBuffer cmd, std::string_view name) {
    Slot& cur = slots_[recording_];
    if (cur.queries + 2 > 2 * max_passes_) return; // drop extra passes
    cur.names.emplace_back(name);
    open_query_ = cur.queries;
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, cur.pool, cur.queries);
    cur.queries += 1;
}

void PassTimestamps::after_pass(VkCommandBuffer cmd) {
    if (open_query_ == ~0u) return;
    Slot& cur = slots_[recording_];
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, cur.pool, cur.queries);
    cur.queries += 1;
    open_query_ = ~0u;
}

} // namespace vulcanGE::render
