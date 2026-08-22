// System scheduler (Plan §4.3): read/write access declarations build a
// conflict DAG per run; non-conflicting systems share a parallel wave on
// the task pool, conflicting ones serialize in declaration order.

#include <algorithm>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

#include <doctest/doctest.h>

#include <vge/async/task_system.hpp>
#include <vge/core/scheduler.hpp>

using namespace vulcanGE;
using namespace std::chrono_literals;

namespace {

struct Pos {
    float x = 0;
};
struct Vel {
    float vx = 0;
};
struct Hp {
    int v = 0;
};

struct Order {
    std::mutex m;
    std::vector<std::string> seq;
    void push(std::string s) {
        std::lock_guard g(m);
        seq.push_back(std::move(s));
    }
    [[nodiscard]] std::size_t index_of(const std::string& s) const {
        const auto it = std::find(seq.begin(), seq.end(), s);
        return it == seq.end() ? ~0uz : static_cast<std::size_t>(it - seq.begin());
    }
};

} // namespace

TEST_CASE("Scheduler: conflicting systems serialize in declaration order") {
    ecs::World w;
    async::TaskSystem pool;
    ecs::SystemScheduler sched(w, pool);
    Order order;

    // write(Pos) then read(Pos): conflict -> B after A.
    sched.add_system<>("A_write_pos", [&](ecs::World&) { order.push("A"); },
                       {}, {ecs::component_id<Pos>()});
    sched.add_system<>("B_read_pos", [&](ecs::World&) { order.push("B"); },
                       {ecs::component_id<Pos>()}, {});
    // write-after-read hazard: C reads Pos, D writes Pos later -> D after C.
    sched.add_system<>("C_read_pos", [&](ecs::World&) { order.push("C"); },
                       {ecs::component_id<Pos>()}, {});
    sched.add_system<>("D_write_pos", [&](ecs::World&) { order.push("D"); },
                       {}, {ecs::component_id<Pos>()});
    // Independent: touches Hp only.
    sched.add_system<>("E_independent", [&](ecs::World&) { order.push("E"); },
                       {}, {ecs::component_id<Hp>()});

    sched.run();
    CHECK(order.seq.size() == 5);
    CHECK(order.index_of("A") < order.index_of("B"));
    CHECK(order.index_of("B") < order.index_of("D")); // via write conflict with C? B vs D:
    // B reads Pos, D writes Pos and D is later -> D after B as well.
    CHECK(order.index_of("C") < order.index_of("D"));

    // Deterministic: a second run produces a valid order again.
    order.seq.clear();
    sched.run();
    CHECK(order.index_of("A") < order.index_of("B"));
    CHECK(order.index_of("C") < order.index_of("D"));
}

TEST_CASE("Scheduler: diamond dependency — D waits for both B and C") {
    ecs::World w;
    async::TaskSystem pool;
    ecs::SystemScheduler sched(w, pool);
    Order order;

    sched.add_system<>("A", [&](ecs::World&) { order.push("A"); },
                       {}, {ecs::component_id<Pos>()});
    sched.add_system<>("B", [&](ecs::World&) { order.push("B"); },
                       {ecs::component_id<Pos>()}, {ecs::component_id<Vel>()});
    sched.add_system<>("C", [&](ecs::World&) { order.push("C"); },
                       {ecs::component_id<Pos>()}, {ecs::component_id<Hp>()});
    sched.add_system<>("D", [&](ecs::World&) { order.push("D"); },
                       {ecs::component_id<Vel>(), ecs::component_id<Hp>()}, {});

    sched.run();
    CHECK(order.seq.size() == 4);
    CHECK(order.index_of("A") < order.index_of("B"));
    CHECK(order.index_of("A") < order.index_of("C"));
    CHECK(order.index_of("B") < order.index_of("D"));
    CHECK(order.index_of("C") < order.index_of("D"));
}

TEST_CASE("Scheduler: independent systems share a parallel wave") {
    ecs::World w;
    async::TaskSystem pool;
    if (pool.worker_count() < 2) {
        MESSAGE("single-worker pool: skipping parallel timing check");
        return;
    }
    ecs::SystemScheduler sched(w, pool);
    sched.add_system<>("slow_pos", [](ecs::World&) { std::this_thread::sleep_for(60ms); },
                       {}, {ecs::component_id<Pos>()});
    sched.add_system<>("slow_vel", [](ecs::World&) { std::this_thread::sleep_for(60ms); },
                       {}, {ecs::component_id<Vel>()});
    sched.add_system<>("slow_hp", [](ecs::World&) { std::this_thread::sleep_for(60ms); },
                       {}, {ecs::component_id<Hp>()});
    const auto t0 = std::chrono::steady_clock::now();
    sched.run();
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 150.0); // 3 x 60 ms serial would be ~180 ms
}

TEST_CASE("Scheduler: systems drive World queries end-to-end") {
    ecs::World w;
    async::TaskSystem pool;
    const ecs::Entity e = w.create();
    w.add(e, Pos{1.0F});
    w.add(e, Vel{2.0F});

    ecs::SystemScheduler sched(w, pool);
    sched.add_system<>("integrate",
                       [](ecs::World& world) {
                           world.each<Pos, Vel>([](Pos& p, Vel& v) { p.x += v.vx; });
                       },
                       {ecs::component_id<Vel>()}, {ecs::component_id<Pos>()});
    sched.add_system<>("clamp",
                       [](ecs::World& world) {
                           world.each<Pos>([](Pos& p) { p.x = std::min(p.x, 2.5F); });
                       },
                       {}, {ecs::component_id<Pos>()});

    sched.run(); // integrate writes Pos; clamp (later, also writes Pos) waits
    CHECK(w.get<Pos>(e)->x == doctest::Approx(2.5F)); // 1+2=3 clamped to 2.5
}
