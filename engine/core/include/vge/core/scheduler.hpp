#pragma once

// vge::ecs::SystemScheduler — Plan §4.3 system scheduling.
// Systems declare component read/write access up front; each run() builds
// the conflict DAG (a system depends on every earlier system whose writes
// intersect its reads/writes, or whose reads intersect its writes) and
// executes non-conflicting systems in parallel waves on the task graph.
// Declaration order breaks conflicts deterministically (§4.4 determinism).

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <vge/core/ecs.hpp>

namespace vulcanGE::async {
class TaskSystem;
}

namespace vulcanGE::ecs {

class SystemScheduler {
public:
    SystemScheduler(World& world, async::TaskSystem& pool) : world_(&world), pool_(&pool) {}

    // Register a system with its access declaration. Order matters: on a
    // conflict, the later system runs after the earlier one.
    template <typename... Ts>
    void add_system(std::string name, std::function<void(World&)> fn,
                    std::vector<ComponentId> reads, std::vector<ComponentId> writes) {
        systems_.push_back(System{.name = std::move(name),
                                  .reads = std::move(reads),
                                  .writes = std::move(writes),
                                  .fn = std::move(fn)});
    }

    // Convenience: components read/written by name.
    template <typename T>
    static ComponentId read() {
        return component_id<T>();
    }

    // Run all systems once: conflict DAG -> parallel waves on the pool.
    void run();

    [[nodiscard]] std::size_t system_count() const noexcept { return systems_.size(); }

private:
    struct System {
        std::string name;
        std::vector<ComponentId> reads;
        std::vector<ComponentId> writes;
        std::function<void(World&)> fn;
    };

    [[nodiscard]] static bool conflicts(const System& a, const System& b);

    World* world_;
    async::TaskSystem* pool_;
    std::vector<System> systems_;
};

} // namespace vulcanGE::ecs
