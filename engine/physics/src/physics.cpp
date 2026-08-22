#include <vge/physics/physics.hpp>

#include <unordered_map>
#include <unordered_set>

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <vge/async/task_system.hpp>
#include <vge/physics/jolt_bridge.hpp>

namespace vulcanGE::physics {

namespace layers {
static constexpr JPH::ObjectLayer obj_static = 0;
static constexpr JPH::ObjectLayer obj_dynamic = 1;
static constexpr JPH::BroadPhaseLayer bp_static(0);
static constexpr JPH::BroadPhaseLayer bp_dynamic(1);
} // namespace layers

namespace {

class BroadPhaseLayers final : public JPH::BroadPhaseLayerInterface {
public:
    [[nodiscard]] std::uint32_t GetNumBroadPhaseLayers() const override { return 2; }
    [[nodiscard]] JPH::BroadPhaseLayer
    GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return layer == layers::obj_static ? layers::bp_static : layers::bp_dynamic;
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override {
        return layer == layers::bp_static ? "static" : "dynamic";
    }
#endif
};

class ObjectVsBroadPhase final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    [[nodiscard]] bool ShouldCollide(JPH::ObjectLayer obj,
                                     JPH::BroadPhaseLayer bp) const override {
        return obj == layers::obj_dynamic || bp == layers::bp_static;
    }
};

class ObjectLayerPairs final : public JPH::ObjectLayerPairFilter {
public:
    [[nodiscard]] bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        return a != layers::obj_static || b != layers::obj_static; // static-static never
    }
};

void ensure_jolt_registered() {
    static const bool registered = [] {
        JPH::RegisterDefaultAllocator();
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
        return true;
    }();
    (void)registered;
}

} // namespace

struct PhysicsWorld::Impl {
    explicit Impl(async::TaskSystem& pool)
        : pool(pool), temp_allocator(8 * 1024 * 1024), job_bridge(pool) {
        physics_system.Init(1024, 0, 1024, 1024, bp_layers, obj_vs_bp, obj_pairs);
    }

    ~Impl() {
        // Jolt's WaitForJobs returns when the last job signals its barrier
        // INSIDE Execute() — the worker then still runs Release() -> FreeJob.
        // Drain the pool before any member (the job free list in particular)
        // is destroyed, or a lingering worker tears down a job concurrently.
        pool.wait_idle();
    }

    async::TaskSystem& pool;
    JPH::TempAllocatorImpl temp_allocator;
    JoltJobSystemBridge job_bridge;
    BroadPhaseLayers bp_layers;
    ObjectVsBroadPhase obj_vs_bp;
    ObjectLayerPairs obj_pairs;
    JPH::PhysicsSystem physics_system;
    std::unordered_map<std::uint32_t, math::Vector4> previous_positions;
    // Live body ids. Jolt's BodyID(uint32) ctor asserts (debug SIGTRAP) on
    // out-of-range indices, so handles must be validated BEFORE any Jolt
    // call — IsAdded() cannot defend a garbage id.
    std::unordered_set<std::uint32_t> live_bodies;
};

PhysicsWorld::PhysicsWorld(async::TaskSystem& pool) : impl_(std::make_unique<Impl>(pool)) {}
PhysicsWorld::PhysicsWorld(PhysicsWorld&&) noexcept = default;
PhysicsWorld& PhysicsWorld::operator=(PhysicsWorld&&) noexcept = default;
PhysicsWorld::~PhysicsWorld() = default;

std::expected<PhysicsWorld, std::string> PhysicsWorld::create(async::TaskSystem& pool) {
    ensure_jolt_registered();
    return PhysicsWorld(pool);
}

BodyHandle PhysicsWorld::add_static_box(math::Vector4 half_extents, math::Vector4 position) {
    const JPH::BoxShapeSettings shape(
        JPH::Vec3(half_extents.x, half_extents.y, half_extents.z));
    const JPH::BodyCreationSettings settings(
        shape.Create().Get(), JPH::RVec3(position.x, position.y, position.z),
        JPH::Quat::sIdentity(), JPH::EMotionType::Static, layers::obj_static);
    const JPH::BodyID id =
        impl_->physics_system.GetBodyInterface().CreateAndAddBody(
            settings, JPH::EActivation::DontActivate);
    impl_->live_bodies.insert(id.GetIndexAndSequenceNumber());
    return {id.GetIndexAndSequenceNumber()};
}

BodyHandle PhysicsWorld::add_dynamic_sphere(float radius, math::Vector4 position) {
    const JPH::SphereShapeSettings shape(radius);
    JPH::BodyCreationSettings settings(
        shape.Create().Get(), JPH::RVec3(position.x, position.y, position.z),
        JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic, layers::obj_dynamic);
    settings.mAllowSleeping = false; // tests assert exact resting contact
    const JPH::BodyID id =
        impl_->physics_system.GetBodyInterface().CreateAndAddBody(settings,
                                                                  JPH::EActivation::Activate);
    impl_->live_bodies.insert(id.GetIndexAndSequenceNumber());
    return {id.GetIndexAndSequenceNumber()};
}

void PhysicsWorld::step(float dt) {
    JPH::BodyInterface& bodies = impl_->physics_system.GetBodyInterface();
    // Snapshot previous positions of dynamic bodies (§11.4 interpolation).
    for (auto& [id, prev] : impl_->previous_positions) {
        prev = position({id});
    }
    impl_->physics_system.Update(dt, 1, &impl_->temp_allocator, &impl_->job_bridge);
    // Register new dynamic bodies in the snapshot map.
    JPH::BodyIDVector active;
    impl_->physics_system.GetActiveBodies(JPH::EBodyType::RigidBody, active);
    for (const JPH::BodyID id : active) {
        impl_->previous_positions.try_emplace(id.GetIndexAndSequenceNumber(),
                                              position({id.GetIndexAndSequenceNumber()}));
    }
    (void)bodies;
}

void PhysicsWorld::apply_impulse(BodyHandle body, math::Vector4 impulse) {
    if (!impl_->live_bodies.contains(body.id)) return; // see live_bodies note
    JPH::BodyInterface& bodies = impl_->physics_system.GetBodyInterface();
    const JPH::BodyID id(body.id);
    bodies.ActivateBody(id); // sleeping bodies ignore impulses
    bodies.AddImpulse(id, JPH::Vec3(impulse.x, impulse.y, impulse.z));
}

math::Vector4 PhysicsWorld::position(BodyHandle body) const {
    const JPH::RVec3 p = impl_->physics_system.GetBodyInterface().GetPosition(
        JPH::BodyID(body.id));
    return {static_cast<float>(p.GetX()), static_cast<float>(p.GetY()),
            static_cast<float>(p.GetZ()), 1.0F};
}

math::Vector4 PhysicsWorld::previous_position(BodyHandle body) const {
    const auto it = impl_->previous_positions.find(body.id);
    return it != impl_->previous_positions.end() ? it->second : position(body);
}

math::Vector4 PhysicsWorld::interpolated_position(BodyHandle body, float alpha) const {
    const math::Vector4 cur = position(body);
    const math::Vector4 prev = previous_position(body);
    return cur * alpha + prev * (1.0F - alpha);
}

} // namespace vulcanGE::physics
