// Jolt physics integration (Plan §11.2/§11.3/§11.4): a dynamic sphere drops
// onto a static floor while the solver's jobs run on the vulcanGE task graph
// via JoltJobSystemBridge. Assertions: the sphere falls under gravity, comes
// to rest exactly on the floor (contact solver works), positions stay finite,
// and the previous/current snapshots interpolate to the midpoint (§11.4).

#include <cmath>

#include <doctest/doctest.h>

#include <vge/async/task_system.hpp>
#include <vge/physics/physics.hpp>

using namespace vulcanGE;

TEST_CASE("Physics: sphere falls onto static floor and rests via the task-graph bridge") {
    async::TaskSystem pool;
    auto world = physics::PhysicsWorld::create(pool);
    REQUIRE(world.has_value());

    // Floor top at y = 0; sphere radius 0.5 starts 5 m above it.
    const physics::BodyHandle floor_body =
        world->add_static_box({50.0F, 1.0F, 50.0F, 0.0F}, {0.0F, -1.0F, 0.0F, 1.0F});
    const physics::BodyHandle ball =
        world->add_dynamic_sphere(0.5F, {0.0F, 5.5F, 0.0F, 1.0F});
    CHECK(floor_body.id != ~0u);
    CHECK(ball.id != ~0u);

    constexpr float dt = 1.0F / 60.0F;
    const float start_y = world->position(ball).y;

    // A few steps in: the sphere is falling (gravity through the bridge).
    // After 0.2 s it should have dropped ~0.5*g*t^2 ~= 0.2 m.
    for (int i = 0; i < 12; ++i) {
        world->step(dt);
    }
    const float mid_y = world->position(ball).y;
    CHECK(mid_y < start_y - 0.15F);

    // Interpolation: halfway between the previous and current snapshots.
    const math::Vector4 cur = world->position(ball);
    const math::Vector4 prev = world->previous_position(ball);
    const math::Vector4 mid = world->interpolated_position(ball, 0.5F);
    CHECK(mid.y == doctest::Approx((cur.y + prev.y) * 0.5F).epsilon(1e-5));

    // Settle: 4 more seconds of simulation.
    for (int i = 0; i < 240; ++i) {
        world->step(dt);
    }
    const math::Vector4 rest = world->position(ball);
    CHECK(std::isfinite(rest.x));
    CHECK(std::isfinite(rest.y));
    CHECK(std::isfinite(rest.z));
    // Resting contact: sphere centre at floor top + radius.
    CHECK(rest.y == doctest::Approx(0.5).epsilon(0.02));
    CHECK(std::abs(rest.x) < 0.05); // no drift
    CHECK(std::abs(rest.z) < 0.05);

    // And it stays there (no jitter blow-up through the bridge).
    for (int i = 0; i < 60; ++i) {
        world->step(dt);
    }
    CHECK(world->position(ball).y == doctest::Approx(0.5).epsilon(0.02));
}

TEST_CASE("Physics: two stacked spheres separate-pile correctly") {
    async::TaskSystem pool;
    auto world = physics::PhysicsWorld::create(pool);
    REQUIRE(world.has_value());

    const physics::BodyHandle floor_body =
        world->add_static_box({50.0F, 1.0F, 50.0F, 0.0F}, {0.0F, -1.0F, 0.0F, 1.0F});
    CHECK(floor_body.id != ~0u);
    const auto bottom = world->add_dynamic_sphere(0.5F, {0.0F, 0.6F, 0.0F, 1.0F});
    const auto top = world->add_dynamic_sphere(0.5F, {0.0F, 1.7F, 0.0F, 1.0F});

    constexpr float dt = 1.0F / 60.0F;
    for (int i = 0; i < 300; ++i) {
        world->step(dt);
    }
    // Bottom sphere rests on the floor, top sphere rests on the bottom one.
    CHECK(world->position(bottom).y == doctest::Approx(0.5).epsilon(0.03));
    CHECK(world->position(top).y == doctest::Approx(1.5).epsilon(0.05));
}

TEST_CASE("Physics: impulse launches a resting sphere (and wakes it)") {
    async::TaskSystem pool;
    auto world = physics::PhysicsWorld::create(pool);
    REQUIRE(world.has_value());

    (void)world->add_static_box({50.0F, 1.0F, 50.0F, 0.0F}, {0.0F, -1.0F, 0.0F, 1.0F});
    const auto ball = world->add_dynamic_sphere(0.5F, {0.0F, 0.6F, 0.0F, 1.0F});

    constexpr float dt = 1.0F / 60.0F;
    for (int i = 0; i < 120; ++i) world->step(dt); // settle on the floor
    const float rest_y = world->position(ball).y;
    CHECK(rest_y == doctest::Approx(0.5).epsilon(0.05));

    // Impulse straight up: sphere must gain height immediately. Note the
    // magnitude: Jolt's default density makes an r=0.5 sphere ~523 kg, so
    // a visible launch needs thousands of kg*m/s, not single digits.
    world->apply_impulse(ball, {0.0F, 5000.0F, 0.0F, 0.0F});
    for (int i = 0; i < 6; ++i) world->step(dt);
    CHECK(world->position(ball).y > rest_y + 0.2F);

    // Invalid handle is a no-op (no crash, no state change).
    world->apply_impulse(physics::BodyHandle{0xDEADBEEFu}, {0, 100, 0, 0});
    for (int i = 0; i < 30; ++i) world->step(dt);
    CHECK(std::isfinite(world->position(ball).y));
}
