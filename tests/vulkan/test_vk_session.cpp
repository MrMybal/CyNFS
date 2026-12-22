// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "vk_helpers.hpp"

#include "cynfs/core/latent.hpp"

using namespace cynfs;
using namespace cynfs_test;

TEST_CASE("vulkan 64^3: Jacobi-4 vs Jacobi-60 vs CyNFS + 4 polish on the same u*") {
    CYNFS_REQUIRE_GPU();
    const TrainedPressure* tp = trainedPressure32();
    REQUIRE(tp != nullptr);
    const GridDims d{64, 64, 64};
    for (ScenePreset preset : {ScenePreset::RisingPlume, ScenePreset::PlumeAroundObstacle}) {
        SceneParams sc{};
        sc.preset = preset;
        sc.windX = 0.1f;
        auto gr = makeVkSceneSession(*host, sc, d, PressureSolver::Jacobi, 60, &tp->model, 4);
        REQUIRE(gr.ok());
        vk::VkNfsSession& s = gr.value();
        REQUIRE(runVkScene(*host, s, sc, 40).ok());
        FluidState snapshot;
        REQUIRE(s.downloadState(host->queue(), host->commandPool(), snapshot).ok());
        const uint64_t frame = s.frame();

        struct Run {
            const char* name;
            PressureSolver solver;
            uint32_t iterations, polish;
            StepStats stats{};
        };
        Run runs[] = {{"jacobi-4", PressureSolver::Jacobi, 4, 0},
                      {"jacobi-60", PressureSolver::Jacobi, 60, 0},
                      {"cynfs+4", PressureSolver::Neural, 0, 4},
                      {"cynfs+0", PressureSolver::Neural, 0, 0}};
        for (Run& r : runs) {
            auto sr = makeVkSceneSession(*host, sc, d, r.solver, r.iterations, &tp->model, r.polish);
            REQUIRE(sr.ok());
            REQUIRE(sr.value().uploadState(host->queue(), host->commandPool(), snapshot).ok());
            for (uint64_t i = 0; i < frame; ++i) sr.value().endStep();
            REQUIRE(runVkScene(*host, sr.value(), sc, 1).ok());
            REQUIRE(sr.value().readStats(host->queue(), host->commandPool(), r.stats).ok());
            std::printf("[cynfs-tests-vulkan] 64^3 %-22s %-9s residual %.4f  max|div| %.4f -> %.4f  rms %.5f\n",
                        scenePresetName(preset), r.name, r.stats.solverResidual, r.stats.before.maxAbs,
                        r.stats.after.maxAbs, r.stats.after.rms);
        }
        // CyNFS + 4 sweeps is clearly better than the same 4 Jacobi sweeps from p = 0.
        CHECK(runs[2].stats.solverResidual < runs[0].stats.solverResidual);
        CHECK(runs[2].stats.after.rms < runs[0].stats.after.rms);
        // Jacobi-60 is the quality reference (reported, not required to be beaten).
        CHECK(runs[1].stats.solverResidual < runs[0].stats.solverResidual);
    }
}

TEST_CASE("vulkan: 300 frames of every scene stay finite and bounded (Jacobi-4 and CyNFS + 4)") {
    CYNFS_REQUIRE_GPU();
    const TrainedPressure* tp = trainedPressure32();
    REQUIRE(tp != nullptr);
    const GridDims d{32, 40, 32};
    for (ScenePreset preset : {ScenePreset::RisingPlume, ScenePreset::MovingObstacle, ScenePreset::PlumeAroundObstacle}) {
        for (PressureSolver solver : {PressureSolver::Jacobi, PressureSolver::Neural}) {
            SceneParams sc{};
            sc.preset = preset;
            sc.windX = 0.1f;
            auto gr = makeVkSceneSession(*host, sc, d, solver, 4, &tp->model, 4);
            REQUIRE(gr.ok());
            vk::VkNfsSession& s = gr.value();
            for (int chunk = 0; chunk < 6; ++chunk) REQUIRE(runVkScene(*host, s, sc, 50).ok());
            CHECK(s.frame() == 300u);
            FluidState st;
            REQUIRE(s.downloadState(host->queue(), host->commandPool(), st).ok());
            StepStats stats{};
            REQUIRE(s.readStats(host->queue(), host->commandPool(), stats).ok());
            INFO(scenePresetName(preset) << " / " << pressureSolverName(solver));
            CHECK(allFinite(st.u));
            CHECK(allFinite(st.v));
            CHECK(allFinite(st.w));
            CHECK(allFinite(st.density));
            CHECK(maxAbs(st.u) < 50.0f);
            CHECK(maxAbs(st.v) < 50.0f);
            CHECK(maxAbs(st.w) < 50.0f);
            CHECK(maxAbs(st.density) <= 1.0001f);
            CHECK(stats.after.rms < stats.before.rms);
            std::printf("[cynfs-tests-vulkan] 300 frames %-22s %-7s max|u| %.3f  rms div %.5f -> %.5f\n",
                        scenePresetName(preset), pressureSolverName(solver),
                        std::max({maxAbs(st.u), maxAbs(st.v), maxAbs(st.w)}), stats.before.rms, stats.after.rms);
        }
    }
}

TEST_CASE("vulkan Mode 2: latent stepper + decoder match the CPU session and roll out 300 frames") {
    CYNFS_REQUIRE_GPU();
    train::LatentDatasetOptions d{};
    d.latentDims = {12, 12, 12};
    SceneParams a{}, b{};
    a.preset = ScenePreset::RisingPlume;
    b.preset = ScenePreset::RisingPlume;
    b.windX = 0.2f;
    b.inflow = 0.8f;
    d.scenes = {a, b};
    d.frames = 50;
    train::LatentTrainOptions t{};
    t.latentDim = 16;
    t.hiddenWidth = 32;
    t.steps = 600;
    t.batchSize = 64;
    NfsModel model{};
    REQUIRE(train::trainLatentModel(d, t, model).ok());

    const GridDims out{32, 32, 32};
    CpuSessionDesc cd{};
    cd.dims = out;
    cd.mode = SimMode::NeuralLatentFluid;
    cd.fp16Emulation = true;
    auto cr = CpuNfsSession::create(cd, &model);
    REQUIRE(cr.ok());

    vk::VkNfsSessionCreateInfo ci{};
    ci.dims = out;
    ci.mode = SimMode::NeuralLatentFluid;
    ci.model = &model;
    auto gr = vk::VkNfsSession::create(host->ctx(), ci);
    REQUIRE(gr.ok());
    vk::VkNfsSession& g = gr.value();
    REQUIRE(g.uploadModel(host->queue(), host->commandPool(), model).ok());

    LatentControls lc{};
    lc.windX = 0.1f;
    cr.value().setLatentControls(lc);
    g.setLatentControls(lc);
    for (int i = 0; i < 20; ++i) REQUIRE(cr.value().step().ok());
    REQUIRE(g.step(host->queue(), host->commandPool(), 20).ok());
    std::vector<float> zg, rho;
    REQUIRE(g.downloadLatent(host->queue(), host->commandPool(), zg).ok());
    const auto zc = cr.value().latent();
    const double ez = relMaxDiff(std::vector<float>(zc.begin(), zc.end()), zg);
    REQUIRE(g.downloadField(host->queue(), host->commandPool(), vk::Field::Density, rho).ok());
    const double er = relMaxDiff(cr.value().state().density, rho);
    std::printf("[cynfs-tests-vulkan] Mode 2 parity after 20 steps: z %.2e, density %.2e\n", ez, er);
    CHECK(ez < 2e-2);
    CHECK(er < 2e-2);

    REQUIRE(g.step(host->queue(), host->commandPool(), 280).ok());
    CHECK(g.frame() == 300u);
    REQUIRE(g.downloadLatent(host->queue(), host->commandPool(), zg).ok());
    REQUIRE(g.downloadField(host->queue(), host->commandPool(), vk::Field::Density, rho).ok());
    std::vector<float> vel;
    REQUIRE(g.downloadField(host->queue(), host->commandPool(), vk::Field::CellVelocity, vel).ok());
    CHECK(allFinite(zg));
    CHECK(allFinite(rho));
    CHECK(allFinite(vel));
    CHECK(maxAbs(rho) < 3.0f * model.latent.densityScale);
}

TEST_CASE("vulkan B3: the latent mode moves at the trained speed whatever the time step") {
    CYNFS_REQUIRE_GPU();
    NfsModel model = makeLatentModel(); // one transition = 0.5
    const auto make = [&](float dt) {
        vk::VkNfsSessionCreateInfo ci{};
        ci.dims = {8, 8, 8};
        ci.mode = SimMode::NeuralLatentFluid;
        ci.params.dt = dt;
        ci.model = &model;
        auto r = vk::VkNfsSession::create(host->ctx(), ci);
        REQUIRE(r.ok());
        REQUIRE(r.value().uploadModel(host->queue(), host->commandPool(), model).ok());
        return std::move(r.value());
    };
    const auto codeAfter = [&](float dt, uint32_t steps) {
        vk::VkNfsSession s = make(dt);
        REQUIRE(s.step(host->queue(), host->commandPool(), steps).ok());
        std::vector<float> z;
        REQUIRE(s.downloadLatent(host->queue(), host->commandPool(), z).ok());
        return z;
    };
    const std::vector<float> want = codeAfter(0.5f, 12);
    CHECK(want != codeAfter(0.5f, 11));
    CHECK(codeAfter(0.25f, 24) == want);
    CHECK(codeAfter(0.25f, 23) == codeAfter(0.5f, 11));
    CHECK(codeAfter(1.0f, 6) == want);
    vk::VkNfsSession s = make(1000.0f);
    CHECK(s.step(host->queue(), host->commandPool()).code == StatusCode::InvalidArgument);
    CHECK(s.frame() == 0u);
    model.basis.zStd[1] = 0.0f;
    CHECK(s.uploadModel(host->queue(), host->commandPool(), model).code == StatusCode::InvalidArgument);
}
