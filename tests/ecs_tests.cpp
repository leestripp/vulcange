// ECS core (Plan §4.3): generational entity IDs, archetype SoA storage with
// migration on add/remove, deferred destruction + flush, queries, and
// change ticks. Destructor counts are tracked to prove no leaks/double-
// destroys across migrations.

#include <string>
#include <vector>

#include <doctest/doctest.h>

#include <vge/core/ecs.hpp>

using namespace vulcanGE;

namespace {

struct Position {
    float x = 0, y = 0, z = 0;
};
struct Velocity {
    float vx = 0, vy = 0, vz = 0;
};
struct Name {
    std::string value;
};

struct Tracked {
    static int alive_count;
    int v = 0;
    Tracked() { ++alive_count; }
    Tracked(const Tracked& o) : v(o.v) { ++alive_count; }
    Tracked(Tracked&& o) noexcept : v(o.v) { ++alive_count; }
    Tracked& operator=(const Tracked&) = delete;
    Tracked& operator=(Tracked&&) = delete;
    ~Tracked() { --alive_count; }
};
int Tracked::alive_count = 0;

} // namespace

TEST_CASE("ECS: add/get across archetype migrations preserves values") {
    ecs::World w;
    const ecs::Entity e = w.create();
    CHECK(w.alive(e));
    CHECK(w.entity_count() == 1);

    w.add(e, Position{1, 2, 3});
    CHECK(w.get<Position>(e)->x == doctest::Approx(1.0F));

    // Adding a second component migrates the entity; the first survives.
    w.add(e, Velocity{4, 5, 6});
    CHECK(w.get<Position>(e)->y == doctest::Approx(2.0F));
    CHECK(w.get<Velocity>(e)->vz == doctest::Approx(6.0F));

    // Third component with a non-trivial type (std::string) migrates too.
    w.add(e, Name{"fox"});
    CHECK(w.get<Name>(e)->value == "fox");
    CHECK(w.get<Position>(e)->z == doctest::Approx(3.0F));

    // Replace-in-place does not migrate or duplicate.
    w.add(e, Position{9, 9, 9});
    CHECK(w.get<Position>(e)->x == doctest::Approx(9.0F));
    CHECK(w.get<Velocity>(e)->vx == doctest::Approx(4.0F));
}

TEST_CASE("ECS: remove migrates down and destroys the dropped component") {
    Tracked::alive_count = 0;
    ecs::World w;
    const ecs::Entity e1 = w.create();
    const ecs::Entity e2 = w.create();
    w.add(e1, Tracked{});
    w.add(e1, Position{1, 1, 1});
    w.add(e2, Tracked{});
    w.add(e2, Position{2, 2, 2});
    CHECK(Tracked::alive_count == 2);

    // Remove Position from e1: Tracked migrates, Position is destroyed.
    CHECK(w.remove<Position>(e1));
    CHECK(w.get<Position>(e1) == nullptr);
    CHECK(w.get<Tracked>(e1) != nullptr);
    CHECK(w.get<Position>(e2)->x == doctest::Approx(2.0F)); // e2 untouched
    CHECK(Tracked::alive_count == 2);

    // Removing the last component detaches the entity (still alive).
    CHECK(w.remove<Tracked>(e1));
    CHECK(Tracked::alive_count == 1);
    CHECK(w.alive(e1));
    CHECK(w.get<Tracked>(e1) == nullptr);
    CHECK_FALSE(w.remove<Tracked>(e1)); // already gone
}

TEST_CASE("ECS: deferred destroy + generational IDs reject stale handles") {
    Tracked::alive_count = 0;
    ecs::World w;
    const ecs::Entity e = w.create();
    w.add(e, Tracked{});
    CHECK(Tracked::alive_count == 1);

    w.destroy(e);
    CHECK_FALSE(w.alive(e));       // dead to queries immediately
    CHECK(w.get<Tracked>(e) == nullptr);
    CHECK(Tracked::alive_count == 1); // storage not freed yet

    w.flush();
    CHECK(Tracked::alive_count == 0); // destructor ran at flush

    // Index recycling: a new entity reuses the slot with a new generation.
    const ecs::Entity e2 = w.create();
    CHECK(e2.index == e.index);
    CHECK(e2.generation != e.generation);
    CHECK(w.alive(e2));
    CHECK_FALSE(w.alive(e)); // stale handle stays dead
    w.add(e2, Tracked{});
    CHECK(Tracked::alive_count == 1);
    CHECK(w.get<Tracked>(e) == nullptr); // stale handle cannot reach it
}

TEST_CASE("ECS: each() iterates matching archetypes; ticks drive change detection") {
    ecs::World w;
    const ecs::Entity a = w.create();
    w.add(a, Position{1, 0, 0});
    w.add(a, Velocity{1, 0, 0});
    const ecs::Entity b = w.create();
    w.add(b, Position{2, 0, 0}); // Position-only archetype
    const ecs::Entity c = w.create();
    w.add(c, Velocity{3, 0, 0}); // Velocity-only archetype

    int pos_vel = 0;
    w.each<Position, Velocity>([&](Position& p, Velocity& v) {
        ++pos_vel;
        p.x += v.vx; // integrate
    });
    CHECK(pos_vel == 1); // only `a` has both
    CHECK(w.get<Position>(a)->x == doctest::Approx(2.0F)); // each() mutation persisted

    int pos_only = 0;
    w.each<Position>([&](Position&) { ++pos_only; });
    CHECK(pos_only == 2); // a and b

    // Change detection: added_after sees only the newest archetype member.
    const std::uint64_t t0 = w.tick();
    const ecs::Entity d = w.create();
    w.add(d, Position{7, 0, 0});
    int added = 0;
    w.each_added<Position>(t0, [&](Position& p) {
        ++added;
        CHECK(p.x == doctest::Approx(7.0F));
    });
    CHECK(added == 1);

    // Modified: get_mut bumps the column tick for the whole archetype column.
    const std::uint64_t t1 = w.tick();
    w.get_mut<Position>(b)->x = 42.0F;
    int modified = 0;
    w.each_modified<Position>(t1, [&](Position&) { ++modified; });
    CHECK(modified >= 1);
}

TEST_CASE("ECS: swap-remove keeps other entities' rows consistent") {
    ecs::World w;
    std::vector<ecs::Entity> ents;
    for (int i = 0; i < 8; ++i) {
        const ecs::Entity e = w.create();
        w.add(e, Position{static_cast<float>(i), 0, 0});
        w.add(e, Name{"e" + std::to_string(i)});
        ents.push_back(e);
    }
    // Destroy a middle entity and flush: the last row swaps into its slot.
    w.destroy(ents[3]);
    w.flush();
    int found = 0;
    w.each<Position, Name>([&](Position& p, Name& n) {
        ++found;
        CHECK(n.value == "e" + std::to_string(static_cast<int>(p.x)));
    });
    CHECK(found == 7);
    // Every surviving handle still resolves to its own value.
    for (std::size_t i = 0; i < ents.size(); ++i) {
        if (i == 3) continue;
        CHECK(w.get<Name>(ents[i])->value == "e" + std::to_string(i));
    }
}
