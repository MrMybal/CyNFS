// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "test_helpers.hpp"

#include "cynfs/train/trainer.hpp"
#include "cynfs/vk/vk_session.hpp"

#include "cynnl/vk/headless_host.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>

namespace cynfs_test {

using namespace cynfs;

// One Vulkan device for the whole test run (nullptr when none is available: tests are skipped).
inline cynnl::vk::HeadlessHost* gpuHost() {
    static std::unique_ptr<cynnl::vk::HeadlessHost> host = [] {
        cynnl::vk::HeadlessHostOptions o{};
        o.printDeviceSummary = true;
        auto r = cynnl::vk::HeadlessHost::create(o);
        return r.ok() ? std::move(r.value()) : nullptr;
    }();
    return host.get();
}

#define CYNFS_REQUIRE_GPU()                                                   \
    cynnl::vk::HeadlessHost* host = cynfs_test::gpuHost();                    \
    if (host == nullptr) {                                                    \
        MESSAGE("no Vulkan device available: test skipped");                  \
        return;                                                               \
    }

inline Result<vk::VkNfsSession> makeVkSceneSession(cynnl::vk::HeadlessHost& host, const SceneParams& scene,
                                                   const GridDims& dims, PressureSolver solver, uint32_t iterations = 60,
                                                   const NfsModel* model = nullptr, uint32_t polish = 4,
                                                   vk::NeuralInferPath path = vk::NeuralInferPath::Auto) {
    vk::VkNfsSessionCreateInfo ci{};
    ci.dims = dims;
    ci.boundary = evaluateScene(scene, dims, 0.0f).boundary;
    ci.params = defaultSimParams(scene.preset);
    ci.solver = solver;
    ci.iterations = iterations;
    ci.polishIterations = polish;
    ci.neuralPath = path;
    ci.model = model;
    auto r = vk::VkNfsSession::create(host.ctx(), ci);
    if (!r.ok()) return r.status();
    if (model != nullptr) {
        if (auto st = r.value().uploadModel(host.queue(), host.commandPool(), *model); !st.ok()) return st;
    }
    return r;
}

// Records `steps` steps of a scene (re-evaluated every step) into one command buffer.
inline Status runVkScene(cynnl::vk::HeadlessHost& host, vk::VkNfsSession& s, const SceneParams& scene, uint32_t steps) {
    Status rec = Status::success();
    auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
        for (uint32_t i = 0; i < steps && rec.ok(); ++i) {
            const SceneFrame f = evaluateScene(scene, s.dims(), s.time());
            s.setBoundary(f.boundary);
            s.setSources(f.sources);
            s.setObstacles(f.obstacles);
            rec = s.recordStep(cmd);
        }
    });
    return st.ok() ? rec : st;
}

// max |a - b| / max(max |a|, eps)
inline double relMaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 1e-12;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        num = std::max(num, double(std::fabs(a[i] - b[i])));
        den = std::max(den, double(std::fabs(a[i])));
    }
    return num / den;
}

// A small pressure dataset + model trained once per test run (GPU trainer when available).
struct TrainedPressure {
    train::PressureDataset data;
    NfsModel model;
    train::TrainReport report;
};

inline const TrainedPressure* trainedPressure32() {
    static std::optional<TrainedPressure> cache;
    static bool done = false;
    if (done) return cache ? &*cache : nullptr;
    done = true;
    train::DatasetOptions d{};
    d.dims = {32, 32, 32};
    SceneParams a{}, b{}, c{};
    a.preset = ScenePreset::RisingPlume;
    b.preset = ScenePreset::PlumeAroundObstacle;
    b.windX = 0.1f;
    c.preset = ScenePreset::MovingObstacle;
    d.scenes = {a, b, c};
    d.warmupSteps = 8;
    d.steps = 40;
    d.sampleEvery = 4;
    auto data = train::generatePressureDataset(d);
    if (!data.ok()) return nullptr;
    TrainedPressure t{};
    t.data = std::move(data.value());
    train::PressureTrainOptions o{};
    o.preset = NeuralPreset::Balanced;
    o.steps = 500;
    o.batchSize = 8192;
    o.learningRate = 2e-3f;
    o.backend = train::Backend::Gpu;
    auto rep = train::trainPressureModel(t.data, o, t.model);
    if (!rep.ok()) {
        std::printf("[cynfs-tests-vulkan] GPU training failed: %s\n", rep.status().message.c_str());
        return nullptr;
    }
    t.report = rep.value();
    cache.emplace(std::move(t));
    return &*cache;
}

} // namespace cynfs_test

namespace cynfs_test {

// Mean of the loss curve over [begin, end) fractions of the steps (robust to the per-sample noise).
inline double meanLoss(const cynfs::train::TrainReport& r, double begin, double end) {
    const size_t n = r.lossCurve.size();
    const size_t a = size_t(begin * double(n)), b = std::max(a + 1, size_t(end * double(n)));
    double s = 0.0;
    for (size_t i = a; i < b && i < n; ++i) s += r.lossCurve[i];
    return s / double(std::min(b, n) - a);
}

} // namespace cynfs_test
