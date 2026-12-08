// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "vk_helpers.hpp"

using namespace cynfs;
using namespace cynfs_test;

TEST_CASE("vulkan train: GPU Split Forward/Backward converges like the CPU trainer (16^3)") {
    CYNFS_REQUIRE_GPU();
    REQUIRE(train::gpuTrainingAvailable());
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

    train::PressureTrainOptions t{};
    t.preset = NeuralPreset::Tiny;
    t.steps = 300;
    t.batchSize = 2048;
    t.learningRate = 3e-3f;
    NfsModel gpuModel{}, cpuModel{};
    t.backend = train::Backend::Gpu;
    auto rg = train::trainPressureModel(data.value(), t, gpuModel);
    REQUIRE(rg.ok());
    t.backend = train::Backend::Cpu;
    auto rc = train::trainPressureModel(data.value(), t, cpuModel);
    REQUIRE(rc.ok());
    CHECK(rg.value().backend == "gpu");
    // Same initial weights, samples and batch cells: the first loss agrees (FP16 GPU inference).
    CHECK(rg.value().first.total == doctest::Approx(rc.value().first.total).epsilon(0.02));
    CHECK(rg.value().last.total < 0.5 * rg.value().first.total);

    const auto eg = train::evaluatePressureModel(data.value(), gpuModel, 4, 60, 0.8f);
    const auto ec = train::evaluatePressureModel(data.value(), cpuModel, 4, 60, 0.8f);
    std::printf("[cynfs-tests-vulkan] 16^3 GPU-trained: loss %.4g -> %.4g in %.2f s | neural+4 %.4f (cpu-trained %.4f) | "
                "jacobi4 %.4f | jacobi60 %.4f\n",
                rg.value().first.total, rg.value().last.total, rg.value().seconds, eg.neuralResidual, ec.neuralResidual,
                eg.jacobiSameResidual, eg.jacobiRefResidual);
    CHECK(eg.neuralResidual < eg.jacobiSameResidual);
}

TEST_CASE("vulkan train: 32^3 dataset, balanced preset (shared fixture)") {
    CYNFS_REQUIRE_GPU();
    const TrainedPressure* tp = trainedPressure32();
    REQUIRE(tp != nullptr);
    const auto ev = train::evaluatePressureModel(tp->data, tp->model, 4, 60, 0.8f);
    std::printf("[cynfs-tests-vulkan] 32^3 (%zu samples) GPU %u steps in %.2f s, loss %.4g -> %.4g | neural %.4f | "
                "neural+4 %.4f | jacobi4 %.4f | jacobi60 %.4f\n",
                tp->data.samples.size(), tp->report.steps, tp->report.seconds, tp->report.first.total,
                tp->report.last.total, ev.neuralOnlyResidual, ev.neuralResidual, ev.jacobiSameResidual,
                ev.jacobiRefResidual);
    INFO("mean loss first 10% " << meanLoss(tp->report, 0.0, 0.1) << " last 10% " << meanLoss(tp->report, 0.9, 1.0));
    CHECK(meanLoss(tp->report, 0.9, 1.0) < 0.5 * meanLoss(tp->report, 0.0, 0.1));
    CHECK(ev.neuralResidual < ev.jacobiSameResidual);
}
