#pragma once

// vge::core::GameClock — Plan §4.5.
// Central clock driving the fixed frame order:
//   [input] -> [fixed sim ticks] -> [variable update] -> [render] -> [present]
// Gameplay simulates at a fixed rate (default 60 Hz) on an accumulator —
// the same pattern physics uses (§11.4) — while rendering interpolates
// between ticks via tick_alpha(). Supports time dilation (slow-mo) and
// pause (zero simulation dt while the UI keeps rendering), plus frame/tick
// counters for deterministic replay (§16.4).

#include <cstdint>

namespace vulcanGE::core {

class GameClock {
public:
    struct Config {
        double tick_rate = 60.0; // fixed simulation rate (Hz)
        double max_frame = 0.25; // clamp on one frame's scaled contribution (s)
    };

    GameClock() : GameClock(Config{}) {}
    explicit GameClock(Config cfg);

    // Advance one rendered frame by real elapsed seconds; returns the number
    // of fixed simulation ticks to run this frame (0 while paused).
    std::uint32_t advance(double real_dt);

    void set_tick_rate(double hz); // > 0; preserves the accumulator phase
    [[nodiscard]] double tick_dt() const noexcept { return tick_dt_; }

    // Time dilation: 1 = real-time, 0.25 = quarter-speed slow-mo.
    void set_time_scale(double s) noexcept { time_scale_ = s < 0.0 ? 0.0 : s; }
    [[nodiscard]] double time_scale() const noexcept { return time_scale_; }

    void set_paused(bool p) noexcept { paused_ = p; }
    [[nodiscard]] bool paused() const noexcept { return paused_; }

    // Interpolation factor between the previous and current tick, [0, 1).
    [[nodiscard]] double tick_alpha() const noexcept { return accumulator_ / tick_dt_; }

    [[nodiscard]] double time() const noexcept { return time_; } // scaled game time
    [[nodiscard]] double real_time() const noexcept { return real_time_; }
    [[nodiscard]] std::uint64_t frame() const noexcept { return frame_; }
    [[nodiscard]] std::uint64_t tick() const noexcept { return tick_; }

private:
    double tick_dt_;
    double max_frame_;
    double accumulator_ = 0.0;
    double time_scale_ = 1.0;
    bool paused_ = false;
    double time_ = 0.0;
    double real_time_ = 0.0;
    std::uint64_t frame_ = 0;
    std::uint64_t tick_ = 0;
};

} // namespace vulcanGE::core
