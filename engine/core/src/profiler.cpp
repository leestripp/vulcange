#include <vge/core/profiler.hpp>

namespace vulcanGE::core {

Profiler::ScopedZone::ScopedZone(Profiler& p, std::string_view name)
    : profiler_(p), zone_(p.zone_index(name)), start_(std::chrono::steady_clock::now()) {}

Profiler::ScopedZone::~ScopedZone() {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                start_)
                          .count();
    profiler_.accums_[zone_].ms_frame += ms;
    profiler_.accums_[zone_].calls += 1;
}

std::uint32_t Profiler::zone_index(std::string_view name) {
    for (std::uint32_t i = 0; i < accums_.size(); ++i) {
        if (accums_[i].name == name) return i;
    }
    accums_.push_back(ZoneAccum{.name = std::string(name)});
    zones_.push_back(ZoneStat{.name = std::string(name)});
    return static_cast<std::uint32_t>(accums_.size() - 1);
}

void Profiler::begin_frame() {
    for (auto& a : accums_) {
        a.ms_frame = 0.0;
        a.calls = 0;
    }
}

void Profiler::end_frame() {
    for (std::size_t i = 0; i < accums_.size(); ++i) {
        zones_[i].ms_last = accums_[i].ms_frame;
        zones_[i].calls = accums_[i].calls;
        zones_[i].ms_ema = zones_[i].ms_ema * 0.9 + accums_[i].ms_frame * 0.1;
    }
}

} // namespace vulcanGE::core
