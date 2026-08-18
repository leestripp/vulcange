#pragma once

// vge::physics::JoltJobSystemBridge — Plan §11.3.
// Maps Jolt solver jobs onto the vulcanGE coroutine task graph
// (vulcanGE::async::TaskSystem). Jolt calls QueueJob/QueueJobs from
// whichever thread runs PhysicsSystem::Update; TaskSystem::submit is
// thread-safe (external submitters use the mutex side channel into the
// Chase-Lev deques), so the mapping is a direct forward. Jobs live in a
// fixed free-list pool exactly like Jolt's own JobSystemThreadPool;
// barriers (CreateBarrier/WaitForJobs) come from JobSystemWithBarrier.

#include <chrono>
#include <cstdint>
#include <thread>

#include <Jolt/Jolt.h>
#include <Jolt/Core/FixedSizeFreeList.h>
#include <Jolt/Core/JobSystemWithBarrier.h>

#include <vge/async/task_system.hpp>

namespace vulcanGE::physics {

class JoltJobSystemBridge final : public JPH::JobSystemWithBarrier {
public:
    explicit JoltJobSystemBridge(async::TaskSystem& pool, std::uint32_t max_jobs = 2048,
                                 std::uint32_t max_barriers = 8)
        : pool_(pool) {
        jobs_.Init(max_jobs, max_jobs);
        Init(max_barriers);
    }

    // Workers plus the thread driving Update (it runs barrier jobs inline).
    [[nodiscard]] int GetMaxConcurrency() const override {
        return static_cast<int>(pool_.worker_count()) + 1;
    }

    [[nodiscard]] JPH::JobSystem::JobHandle
    CreateJob(const char* name, JPH::ColorArg color, const JPH::JobSystem::JobFunction& fn,
              std::uint32_t num_dependencies) override {
        std::uint32_t index = 0;
        for (;;) {
            index = jobs_.ConstructObject(name, color, this, fn, num_dependencies);
            if (index != JobPool::cInvalidObjectIndex) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        JPH::JobSystem::Job* job = &jobs_.Get(index);
        // The handle keeps a reference; the job may complete immediately.
        JPH::JobSystem::JobHandle handle(job);
        if (num_dependencies == 0) {
            QueueJob(job);
        }
        return handle;
    }

    // Enqueue one job onto the fiber task graph (§11.3). The queue reference
    // is released by the worker after execution; Jolt's barrier bookkeeping
    // fires when the job's refcount reaches zero.
    void QueueJob(JPH::JobSystem::Job* job) override {
        job->AddRef();
        pool_.submit([job]() {
            job->Execute();
            job->Release();
        });
    }

    void QueueJobs(JPH::JobSystem::Job** jobs, std::uint32_t num_jobs) override {
        for (std::uint32_t i = 0; i < num_jobs; ++i) {
            QueueJob(jobs[i]);
        }
    }

protected:
    void FreeJob(JPH::JobSystem::Job* job) override { jobs_.DestructObject(job); }

private:
    using JobPool = JPH::FixedSizeFreeList<JPH::JobSystem::Job>;

    async::TaskSystem& pool_;
    JobPool jobs_;
};

} // namespace vulcanGE::physics
