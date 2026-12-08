// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Engine integration conventions inherited from CyNNL 0.4: the host's IParallelExecutor runs every
// CPU chunk of CyNFS (no thread of its own), and the host allocator receives CyNNL's long-lived
// memory (the networks of an NfsModel), which is returned once the model is destroyed.

#include "test_helpers.hpp"

#include "cynfs/core/format.hpp"

#include "cynnl/core/executor.hpp"
#include "cynnl/core/host_allocator.hpp"

#include <doctest/doctest.h>

#include <atomic>
#include <cstdlib>
#include <new>

using namespace cynfs;
using namespace cynfs_test;

namespace {

// Runs the tasks one after the other on the calling thread, counting them.
class SerialExecutor final : public cynnl::IParallelExecutor {
public:
    void run(uint32_t taskCount, TaskFn task, void* context) override {
        runs.fetch_add(1);
        for (uint32_t t = 0; t < taskCount; ++t) task(context, t);
        tasks.fetch_add(taskCount);
    }
    [[nodiscard]] uint32_t concurrency() const noexcept override { return 4u; }
    std::atomic<uint64_t> runs{0}, tasks{0};
};

struct CountingHeap {
    std::atomic<int64_t> live{0};
    std::atomic<uint64_t> calls{0};
    static void* alloc(void* user, size_t bytes, size_t alignment) {
        auto* h = static_cast<CountingHeap*>(user);
        h->live.fetch_add(int64_t(bytes));
        h->calls.fetch_add(1);
        return ::operator new(bytes, std::align_val_t(alignment));
    }
    static void release(void* user, void* p, size_t bytes, size_t alignment) {
        static_cast<CountingHeap*>(user)->live.fetch_sub(int64_t(bytes));
        ::operator delete(p, std::align_val_t(alignment));
    }
};

} // namespace

TEST_CASE("integration: CPU simulation runs on the host IParallelExecutor") {
    SerialExecutor executor;
    cynnl::setParallelExecutor(&executor);
    SceneParams sc{};
    sc.preset = ScenePreset::PlumeAroundObstacle;
    auto s = makeSceneSession(sc, GridDims{24, 24, 24}, PressureSolver::Pcg);
    REQUIRE(s.ok());
    REQUIRE(runScene(s.value(), sc, 3).ok());
    cynnl::setParallelExecutor(nullptr);
    CHECK(executor.runs.load() > 0u);
    CHECK(executor.tasks.load() >= 2u * executor.runs.load());
    CHECK(allFinite(s.value().state().density));
}

TEST_CASE("integration: model networks live in the host allocator and are returned") {
    CountingHeap heap;
    const cynnl::HostAllocatorCallbacks cb{&heap, &CountingHeap::alloc, &CountingHeap::release};
    cynnl::setHostAllocator(&cb);
    {
        NfsModel model{};
        auto net = cynnl::CpuNetwork::create(makePressureNetworkConfig(NeuralPreset::Balanced, kDefaultPyramidLevels));
        REQUIRE(net.ok());
        model.pressureNet = std::move(net.value());
        model.hasPressure = true;
        CHECK(heap.calls.load() > 0u);
        CHECK(heap.live.load() > 0);
        auto bytes = serializeModel(model);
        REQUIRE(bytes.ok());
        auto back = deserializeModel(bytes.value());
        REQUIRE(back.ok());
    }
    cynnl::setHostAllocator(nullptr);
    CHECK(heap.live.load() == 0);
}
