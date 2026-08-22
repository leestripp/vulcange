#pragma once

// vge::physics::PhysicsWorld — Plan §11.3/§11.4.
// Minimal Jolt-backed rigid body world: static colliders + dynamic bodies
// stepped at a fixed timestep on the engine task graph via
// JoltJobSystemBridge. Each step snapshots previous dynamic transforms so
// rendering can interpolate: x_render = a * x_current + (1-a) * x_previous.
// Jolt types stay out of the public header (pimpl) — the engine ABI never
// leaks third-party physics types.

#include <cstdint>
#include <expected>
#include <memory>
#include <string>

#include <vge/math/vector4.hpp>

namespace vulcanGE::async {
class TaskSystem;
}

namespace vulcanGE::physics {

struct BodyHandle {
    std::uint32_t id = ~0u; // index into Jolt's body array
};

[[nodiscard]] constexpr bool operator==(BodyHandle a, BodyHandle b) noexcept {
    return a.id == b.id;
}

class PhysicsWorld {
public:
    PhysicsWorld(PhysicsWorld&&) noexcept;
    PhysicsWorld& operator=(PhysicsWorld&&) noexcept;
    ~PhysicsWorld();

    // Registers Jolt types/allocators on first use and builds the world on
    // the given task pool.
    [[nodiscard]] static std::expected<PhysicsWorld, std::string>
    create(async::TaskSystem& pool);

    [[nodiscard]] BodyHandle add_static_box(math::Vector4 half_extents,
                                            math::Vector4 position);
    [[nodiscard]] BodyHandle add_dynamic_sphere(float radius, math::Vector4 position);

    // One fixed step (the caller owns the accumulator, §11.4). Snapshots
    // previous dynamic positions before the step.
    void step(float dt);

    // Instantaneous momentum change (kg*m/s) at the centre of mass; wakes
    // the body. No-op on static bodies and invalid handles.
    void apply_impulse(BodyHandle body, math::Vector4 impulse);

    [[nodiscard]] math::Vector4 position(BodyHandle body) const;
    [[nodiscard]] math::Vector4 previous_position(BodyHandle body) const;
    [[nodiscard]] math::Vector4 interpolated_position(BodyHandle body, float alpha) const;

private:
    explicit PhysicsWorld(async::TaskSystem& pool);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vulcanGE::physics
