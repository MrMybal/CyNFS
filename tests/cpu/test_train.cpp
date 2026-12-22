// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynfs/train/trainer.hpp"

#include <doctest/doctest.h>

#include <cstdio>

using namespace cynfs;
using namespace cynfs_test;

TEST_CASE("train: CPU pressure predictor converges and beats Jacobi with the same sweeps") {
    train::DatasetOptions d{};
    d.dims = {16, 16, 16};
    SceneParams a{}, b{};
    a.preset = ScenePreset::RisingPlume;
    b.preset = ScenePreset::PlumeAroundObstacle;
    b.windX = 0.1f;
    d.scenes = {a, b};
    d.warmupSteps = 6;
    d.steps = 40;
    d.sampleEvery = 4;
    auto data = train::generatePressureDataset(d);
    REQUIRE(data.ok());
    REQUIRE(data.value().samples.size() >= 10u);
    for (const auto& s : data.value().samples) {
        const ObstacleField obs = train::obstacleFieldFromIds(s.dims, s.solidId);
        PoissonSystem sys;
        buildPoissonSystem(s.dims, obs, s.boundary.openMask(), sys);
        CHECK(poissonRelativeResidual(sys, s.divergence, s.pressureGT) < 1e-5);
    }

    NfsModel model{};
    train::PressureTrainOptions t{};
    t.preset = NeuralPreset::Tiny;
    t.steps = 300;
    t.batchSize = 2048;
    t.learningRate = 3e-3f;
    t.backend = train::Backend::Cpu;
    auto rep = train::trainPressureModel(data.value(), t, model);
    REQUIRE(rep.ok());
    CHECK(rep.value().backend == "cpu");
    CHECK(model.hasPressure);
    CHECK(model.pressure.outputScale > 0.0f);
    INFO("loss " << rep.value().first.total << " -> " << rep.value().last.total);
    CHECK(rep.value().last.total < 0.5 * rep.value().first.total);

    const auto ev = train::evaluatePressureModel(data.value(), model, 4, 60, 0.8f);
    std::printf("[cynfs-tests-cpu] 16^3 residual: neural %.4f | neural+4 %.4f | jacobi4 %.4f | jacobi60 %.4f\n",
                ev.neuralOnlyResidual, ev.neuralResidual, ev.jacobiSameResidual, ev.jacobiRefResidual);
    CHECK(ev.neuralResidual < ev.jacobiSameResidual);
    CHECK(ev.neuralOnlyResidual < 1.0);

    // The trained model drives a stable simulation.
    SceneParams sc{};
    sc.preset = ScenePreset::RisingPlume;
    auto sr = makeSceneSession(sc, {16, 16, 16}, PressureSolver::Neural, 60, &model, 4);
    REQUIRE(sr.ok());
    REQUIRE(runScene(sr.value(), sc, 60).ok());
    CHECK(allFinite(sr.value().state().v));
    CHECK(sr.value().lastStats().after.rms < sr.value().lastStats().before.rms);
}

TEST_CASE("train: latent model (PCA + CyNNL stepper) learns the dynamics and rolls out stably") {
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
    t.steps = 800;
    t.batchSize = 64;
    NfsModel model{};
    auto rep = train::trainLatentModel(d, t, model);
    REQUIRE(rep.ok());
    const auto& r = rep.value();
    std::printf("[cynfs-tests-cpu] latent: K %u, PCA error %.4f, rollout error %.4f, loss %.4g -> %.4g\n",
                r.latentDim, r.pcaReconstructionError, r.rolloutError, r.train.first.total, r.train.last.total);
    CHECK(model.hasLatent);
    CHECK(r.latentDim == 16u);
    CHECK(model.latent.transitionDt == 0.5f); // 1 step of 0.5 per frame
    CHECK(r.pcaReconstructionError < 0.35);
    CHECK(r.train.last.total < 0.5 * r.train.first.total);
    CHECK(std::isfinite(r.rolloutError));
    CHECK(r.rolloutError < 1.0);

    // Mode 2 session: decode to a finer grid, 300 frames stay bounded.
    CpuSessionDesc sd{};
    sd.dims = {24, 24, 24};
    sd.mode = SimMode::NeuralLatentFluid;
    auto sr = CpuNfsSession::create(sd, &model);
    REQUIRE(sr.ok());
    for (int i = 0; i < 300; ++i) REQUIRE(sr.value().step().ok());
    CHECK(allFinite(sr.value().state().density));
    for (float z : sr.value().latent()) CHECK(std::isfinite(z));
    CHECK(maxAbs(sr.value().state().density) < 3.0f * model.latent.densityScale);
}
