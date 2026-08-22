#include <vge/core/clock.hpp>

#include <algorithm>

namespace vulcanGE::core {

GameClock::GameClock(Config cfg)
    : tick_dt_(1.0 / (cfg.tick_rate > 0.0 ? cfg.tick_rate : 60.0)),
      max_frame_(cfg.max_frame > 0.0 ? cfg.max_frame : 0.25) {}

std::uint32_t GameClock::advance(double real_dt) {
    ++frame_;
    real_time_ += std::max(real_dt, 0.0);
    if (paused_) return 0;

    // Clamp the scaled contribution so a hitch + high timescale cannot
    // spiral into an unbounded tick catch-up storm.
    const double scaled = std::min(real_dt * time_scale_, max_frame_);
    time_ += std::max(scaled, 0.0);
    accumulator_ += std::max(scaled, 0.0);

    const auto ticks = static_cast<std::uint32_t>(accumulator_ / tick_dt_);
    accumulator_ -= static_cast<double>(ticks) * tick_dt_;
    tick_ += ticks;
    return ticks;
}

void GameClock::set_tick_rate(double hz) {
    if (hz <= 0.0) return;
    tick_dt_ = 1.0 / hz;
    accumulator_ = std::min(accumulator_, tick_dt_); // stay within [0, dt)
}

} // namespace vulcanGE::core
