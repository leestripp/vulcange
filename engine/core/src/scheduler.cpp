#include <vge/core/scheduler.hpp>

#include <algorithm>

#include <vge/async/task_system.hpp>

namespace vulcanGE::ecs {

bool SystemScheduler::conflicts(const System& a, const System& b) {
    // a precedes b: they conflict if a.writes touches anything b accesses,
    // or b.writes touches anything a reads (write-after-read).
    const auto hits = [](const std::vector<ComponentId>& xs,
                         const std::vector<ComponentId>& ys) {
        return std::any_of(xs.begin(), xs.end(), [&](ComponentId c) {
            return std::find(ys.begin(), ys.end(), c) != ys.end();
        });
    };
    if (hits(a.writes, b.reads) || hits(a.writes, b.writes)) return true;
    return hits(b.writes, a.reads);
}

void SystemScheduler::run() {
    const std::size_t n = systems_.size();
    // Dependencies: i depends on every earlier conflicting system.
    std::vector<std::uint32_t> remaining(n, 0);
    std::vector<std::vector<std::uint32_t>> dependents(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (conflicts(systems_[j], systems_[i])) {
                dependents[j].push_back(static_cast<std::uint32_t>(i));
                remaining[i] += 1;
            }
        }
    }

    // Wave execution: submit every system whose dependencies finished, then
    // barrier. Non-conflicting systems share a wave and run in parallel.
    std::vector<bool> done(n, false);
    std::size_t finished = 0;
    while (finished < n) {
        std::size_t wave = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (done[i] || remaining[i] != 0) continue;
            done[i] = true; // claimed for this wave
            ++wave;
            pool_->submit([this, i] { systems_[i].fn(*world_); });
        }
        pool_->wait_idle(); // wave barrier (deterministic, §4.4)
        for (std::size_t i = 0; i < n; ++i) {
            if (!done[i]) continue;
            if (remaining[i] == ~0u) continue; // already accounted
            remaining[i] = ~0u;                // mark accounted
            ++finished;
            for (const std::uint32_t d : dependents[i]) remaining[d] -= 1;
        }
        (void)wave;
    }
}

} // namespace vulcanGE::ecs
