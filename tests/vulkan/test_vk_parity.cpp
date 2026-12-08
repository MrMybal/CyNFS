// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// CPU / GPU parity: the Slang kernels reproduce the C++ reference formula for formula.

#include "vk_helpers.hpp"

#include "cynfs/core/format.hpp"

using namespace cynfs;
using namespace cynfs_test;

namespace {

// Runs `warm` CPU steps, uploads the state to a GPU session, then compares `steps` steps of both.
void checkStepParity(cynnl::vk::HeadlessHost& host, const SceneParams& scene, const GridDims& dims, uint32_t warm,
                     uint32_t steps, double tol, AdvectionScheme adv = AdvectionScheme::MacCormack) {
    auto cr = makeSceneSession(scene, dims, PressureSolver::Jacobi, 60);
    REQUIRE(cr.ok());
    CpuNfsSession& cpu = cr.value();
    SimParams prm = defaultSimParams(scene.preset);
    prm.advection = adv;
    cpu.setParams(prm);
    REQUIRE(runScene(cpu, scene, warm).ok());

    auto gr = makeVkSceneSession(host, scene, dims, PressureSolver::Jacobi, 60);
    REQUIRE(gr.ok());
    vk::VkNfsSession& gpu = gr.value();
    gpu.setParams(prm);
    REQUIRE(gpu.uploadState(host.queue(), host.commandPool(), cpu.state()).ok());
    // Same time origin so the scene (moving obstacles) is evaluated at the same instants.
    for (uint64_t i = 0; i < cpu.frame(); ++i) gpu.endStep();

    REQUIRE(runScene(cpu, scene, steps).ok());
    REQUIRE(runVkScene(host, gpu, scene, steps).ok());

    FluidState g;
    REQUIRE(gpu.downloadState(host.queue(), host.commandPool(), g).ok());
    const FluidState& c = cpu.state();
    const double du = relMaxDiff(c.u, g.u), dv = relMaxDiff(c.v, g.v), dw = relMaxDiff(c.w, g.w);
    const double dd = relMaxDiff(c.density, g.density), dt = relMaxDiff(c.temperature, g.temperature);
    std::vector<float> p;
    REQUIRE(gpu.downloadField(host.queue(), host.commandPool(), vk::Field::Pressure, p).ok());
    const double dp = relMaxDiff(std::vector<float>(cpu.pressure().begin(), cpu.pressure().end()), p);
    std::printf("[cynfs-tests-vulkan] parity %s %ux%ux%u, %u step(s): u %.2e v %.2e w %.2e rho %.2e T %.2e p %.2e\n",
                scenePresetName(scene.preset), dims.nx, dims.ny, dims.nz, steps, du, dv, dw, dd, dt, dp);
    CHECK(du < tol);
    CHECK(dv < tol);
    CHECK(dw < tol);
    CHECK(dd < tol);
    CHECK(dt < tol);
    CHECK(dp < tol);

    StepStats gs{};
    REQUIRE(gpu.readStats(host.queue(), host.commandPool(), gs).ok());
    const StepStats& cs = cpu.lastStats();
    CHECK(gs.before.maxAbs == doctest::Approx(cs.before.maxAbs).epsilon(tol * 10));
    CHECK(gs.after.maxAbs == doctest::Approx(cs.after.maxAbs).epsilon(0.05).scale(1e-6));
    CHECK(gs.solverResidual == doctest::Approx(cs.solverResidual).epsilon(0.02));
}

} // namespace

TEST_CASE("vulkan parity: one step of every scene matches the CPU reference at 64^3 (Jacobi-60)") {
    CYNFS_REQUIRE_GPU();
    for (ScenePreset preset : {ScenePreset::RisingPlume, ScenePreset::MovingObstacle, ScenePreset::PlumeAroundObstacle}) {
        SceneParams sc{};
        sc.preset = preset;
        sc.windX = 0.1f;
        INFO(scenePresetName(preset));
        checkStepParity(*host, sc, {64, 64, 64}, 12, 1, 2e-4);
    }
}

TEST_CASE("vulkan parity: 10 steps stay close to the CPU trajectory (48x40x32, semi-Lagrangian and MacCormack)") {
    CYNFS_REQUIRE_GPU();
    SceneParams sc{};
    sc.preset = ScenePreset::PlumeAroundObstacle;
    sc.windX = 0.15f;
    checkStepParity(*host, sc, {48, 40, 32}, 6, 10, 5e-3, AdvectionScheme::MacCormack);
    checkStepParity(*host, sc, {48, 40, 32}, 6, 10, 5e-3, AdvectionScheme::SemiLagrangian);
}

TEST_CASE("vulkan parity: Red-Black Gauss-Seidel matches the CPU solver") {
    CYNFS_REQUIRE_GPU();
    SceneParams sc{};
    sc.preset = ScenePreset::RisingPlume;
    const GridDims d{32, 32, 32};
    auto cr = makeSceneSession(sc, d, PressureSolver::RedBlackGaussSeidel, 30);
    REQUIRE(cr.ok());
    REQUIRE(runScene(cr.value(), sc, 10).ok());
    auto gr = makeVkSceneSession(*host, sc, d, PressureSolver::RedBlackGaussSeidel, 30);
    REQUIRE(gr.ok());
    REQUIRE(gr.value().uploadState(host->queue(), host->commandPool(), cr.value().state()).ok());
    for (int i = 0; i < 10; ++i) gr.value().endStep();
    REQUIRE(runScene(cr.value(), sc, 1).ok());
    REQUIRE(runVkScene(*host, gr.value(), sc, 1).ok());
    std::vector<float> p;
    REQUIRE(gr.value().downloadField(host->queue(), host->commandPool(), vk::Field::Pressure, p).ok());
    const auto& cp = cr.value().pressure();
    CHECK(relMaxDiff(std::vector<float>(cp.begin(), cp.end()), p) < 1e-4);
}

TEST_CASE("vulkan parity: neural pressure (inline cynnlEvalInline and batch recordInfer, FP16) matches CpuPressurePredictor") {
    CYNFS_REQUIRE_GPU();
    // Weights do not matter for parity: a freshly initialised predictor.
    NfsModel model{};
    for (NeuralPreset preset : {NeuralPreset::Tiny, NeuralPreset::Balanced}) {
        auto net = cynnl::CpuNetwork::create(makePressureNetworkConfig(preset, kDefaultPyramidLevels, 5));
        REQUIRE(net.ok());
        model.pressureNet = std::move(net.value());
        model.hasPressure = true;
        model.pressure.preset = preset;
        model.pressure.outputScale = 0.7f;
        SceneParams sc{};
        sc.preset = ScenePreset::PlumeAroundObstacle;
        const GridDims d{40, 36, 28};
        for (vk::NeuralInferPath path : {vk::NeuralInferPath::Inline, vk::NeuralInferPath::Batch}) {
            auto gr = makeVkSceneSession(*host, sc, d, PressureSolver::Neural, 0, &model, /*polish=*/0, path);
            REQUIRE(gr.ok());
            CHECK(gr.value().neuralInferPath() == path);
            REQUIRE(runVkScene(*host, gr.value(), sc, 8).ok());
            std::vector<float> div, ids, p;
            REQUIRE(gr.value().downloadField(host->queue(), host->commandPool(), vk::Field::Divergence, div).ok());
            REQUIRE(gr.value().downloadField(host->queue(), host->commandPool(), vk::Field::SolidId, ids).ok());
            REQUIRE(gr.value().downloadField(host->queue(), host->commandPool(), vk::Field::Pressure, p).ok());
            ObstacleField obs;
            obs.dims = d;
            obs.solidId.resize(d.cellCount());
            for (size_t c = 0; c < ids.size(); ++c) obs.solidId[c] = std::bit_cast<uint32_t>(ids[c]);
            std::vector<float> ref(d.cellCount());
            CpuPressurePredictor pred;
            const DomainBoundary b = evaluateScene(sc, d, 0.0f).boundary;
            pred.predict(model.pressureNet, model.pressure, obs, b, div, ref, /*fp16=*/true);
            const double e = relMaxDiff(ref, p);
            std::printf("[cynfs-tests-vulkan] neural parity (%s, %s): rel. max diff %.2e\n", neuralPresetName(preset),
                        path == vk::NeuralInferPath::Inline ? "inline" : "batch", e);
            CHECK(e < 2e-2);
        }
    }
}
