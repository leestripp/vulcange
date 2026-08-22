#pragma once

// vge::core::Profiler — Plan §16.1 (CPU side).
// Lightweight scoped-zone CPU profiler: RAII zones accumulate wall time per
// named scope; end_frame() folds the frame's totals into per-zone EMA stats
// for the debug HUD. Single-threaded by contract — one Profiler per thread
// (the task graph gets per-worker instances in a later phase; §16.1 Tracy
// integration complements this for deep tracing).

#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vulcanGE::core {

class Profiler {
public:
    struct ZoneStat {
        std::string name;
        double ms_last = 0.0; // this frame's total
        double ms_ema = 0.0;  // smoothed (10% blend)
        std::uint32_t calls = 0;
    };

    class ScopedZone {
    public:
        ScopedZone(Profiler& p, std::string_view name);
        ~ScopedZone();
        ScopedZone(const ScopedZone&) = delete;
        ScopedZone& operator=(const ScopedZone&) = delete;

    private:
        Profiler& profiler_;
        std::uint32_t zone_;
        std::chrono::steady_clock::time_point start_;
    };

    void begin_frame(); // zero per-frame accumulators
    void end_frame();   // fold frame totals into EMAs (calls this on frame N-1 data)

    // Stats from the last completed frame, in registration order.
    [[nodiscard]] const std::vector<ZoneStat>& zones() const { return zones_; }

    // RAII helper: measures until end of scope.
    [[nodiscard]] ScopedZone scope(std::string_view name) { return ScopedZone(*this, name); }

private:
    friend class ScopedZone;
    struct ZoneAccum {
        std::string name;
        double ms_frame = 0.0;
        std::uint32_t calls = 0;
    };
    [[nodiscard]] std::uint32_t zone_index(std::string_view name);

    std::vector<ZoneAccum> accums_;
    std::vector<ZoneStat> zones_;
};

} // namespace vulcanGE::core

// Convenience: VGE_PROFILE_ZONE(profiler, "physics");
#define VGE_ZONE_CONCAT_INNER(a, b) a##b
#define VGE_ZONE_CONCAT(a, b) VGE_ZONE_CONCAT_INNER(a, b)
#define VGE_PROFILE_ZONE(profiler, name) \
    const auto VGE_ZONE_CONCAT(vge_zone_, __LINE__) = (profiler).scope(name)
