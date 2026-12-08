// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// cynfs::train - dataset generation (CPU Stable Fluids reference + PCG ground truth) and training
// of the two CyNFS models with CyNNL 0.4.0:
//   - pressure predictor: Split Forward / Backward with the host gradient of the combined loss
//     L = wL2 * L2(q, qGT) + lambda_div * ||dn + K A q||^2 (physics_loss.hpp);
//     CPU: CpuNetwork::infer + trainStepFromOutputGrad; GPU: VkNetwork recordInfer + loss-gradient
//     kernel + recordTrainForward / recordTrainBackward (trainer_gpu.cpp).
//   - latent model: PCA basis + CyNNL stepper trained on (z_t, controls) -> z_{t+1} - z_t.

#pragma once

#include "cynfs/core/cpu_session.hpp"
#include "cynfs/core/format.hpp"
#include "cynfs/core/physics_loss.hpp"
#include "cynfs/core/scene.hpp"

#include <functional>
#include <string>
#include <vector>

namespace cynfs::train {

enum class Backend : uint32_t { Auto = 0, Cpu = 1, Gpu = 2 };
[[nodiscard]] const char* backendName(Backend b) noexcept;

using LogFn = std::function<void(const std::string&)>;

// One projection problem: divergence of u*, solid cells, boundary and the exact pressure.
struct PressureSample {
    GridDims dims{};
    DomainBoundary boundary{};
    std::vector<uint32_t> solidId;
    std::vector<float> divergence;
    std::vector<float> pressureGT;
};

struct PressureDataset {
    std::vector<PressureSample> samples;
};

struct DatasetOptions {
    GridDims dims{32, 32, 32};
    std::vector<SceneParams> scenes{SceneParams{}};
    uint32_t warmupSteps = 8;      // steps before the first sample
    uint32_t steps = 48;           // simulated steps per scene after warm-up
    uint32_t sampleEvery = 4;      // keep one projection problem every N steps
    PressureSolver evolveSolver = PressureSolver::Pcg; // solver that advances the simulation
    uint32_t evolveIterations = 60;
    PcgOptions groundTruth{1e-7, 4000};
};

// Simulates every scene on the CPU reference and records the projection problems.
[[nodiscard]] Result<PressureDataset> generatePressureDataset(const DatasetOptions& options, const LogFn& log = {});

// Rebuilds the obstacle field of a sample (ids only, no analytic velocity).
[[nodiscard]] ObstacleField obstacleFieldFromIds(const GridDims& dims, std::span<const uint32_t> solidId);

struct PressureTrainOptions {
    NeuralPreset preset = NeuralPreset::Balanced;
    uint32_t pyramidLevels = kDefaultPyramidLevels;
    uint32_t steps = 400;
    uint32_t batchSize = 16384;
    float learningRate = 2e-3f;
    PhysicsLossParams loss{};
    uint32_t polishIterations = 4;
    uint64_t seed = 1234;
    Backend backend = Backend::Auto;
    uint32_t logEvery = 50;
};

struct TrainReport {
    std::string backend;
    uint32_t steps = 0;
    double seconds = 0.0;
    PhysicsLossTerms first{};
    PhysicsLossTerms last{};      // mean over the last 10% of the steps
    std::vector<float> lossCurve; // total loss per step
};

// K = RMS of p_GT / s over the fluid cells of the dataset.
[[nodiscard]] float computeOutputScale(const PressureDataset& data);

// Per-sample tensors shared by both backends.
struct PreparedSample {
    ObstacleField obstacles;
    PoissonSystem poisson;
    DivergencePyramid pyramid;
    std::vector<float> dn;   // d / s
    std::vector<float> qGT;  // p_GT / (s K)
};
[[nodiscard]] PreparedSample prepareSample(const PressureSample& s, uint32_t pyramidLevels, float outputScale);

// Uniform pseudo-random cell selection shared by the CPU and GPU trainers (cynfsHash in Slang).
[[nodiscard]] uint32_t cynfsHash(uint32_t v) noexcept;
[[nodiscard]] inline uint32_t batchCell(uint32_t seed, uint32_t i, uint32_t cellCount) noexcept {
    return cynfsHash(seed * 0x9E3779B9u + i) % cellCount;
}

// Creates model.pressureNet (or keeps a compatible one) and fills model.pressure (outputScale from
// the dataset when the network is new).
[[nodiscard]] Status initPressureModel(const PressureDataset& data, const PressureTrainOptions& options, NfsModel& model);

// Trains (or continues training) model.pressureNet; fills model.pressure and sets hasPressure.
// Backend::Gpu requires a Vulkan build and a device; Auto falls back to the CPU.
[[nodiscard]] Result<TrainReport> trainPressureModel(const PressureDataset& data, const PressureTrainOptions& options,
                                                     NfsModel& model, const LogFn& log = {});
[[nodiscard]] Result<TrainReport> trainPressureModelCpu(const PressureDataset& data,
                                                        const PressureTrainOptions& options, NfsModel& model,
                                                        const LogFn& log = {});
#if CYNFS_HAS_VULKAN && CYNFS_HAS_VK_HEADLESS
[[nodiscard]] Result<TrainReport> trainPressureModelGpu(const PressureDataset& data,
                                                        const PressureTrainOptions& options, NfsModel& model,
                                                        const LogFn& log = {});
#endif
[[nodiscard]] bool gpuTrainingAvailable() noexcept;

// Divergence quality of a model on a dataset: mean over samples of the relative residual
// ||A p + d|| / ||d|| after prediction + `polish` Jacobi sweeps, compared with Jacobi alone.
struct PressureEvalReport {
    double neuralResidual = 0.0;      // neural + polish
    double neuralOnlyResidual = 0.0;  // neural, no polish
    double jacobiSameResidual = 0.0;  // Jacobi with the same number of sweeps as the polish
    double jacobiRefResidual = 0.0;   // Jacobi with `referenceIterations` sweeps
    uint32_t referenceIterations = 60;
};
[[nodiscard]] PressureEvalReport evaluatePressureModel(const PressureDataset& data, const NfsModel& model,
                                                       uint32_t polish, uint32_t referenceIterations, float omega,
                                                       bool fp16 = false);

// ---------------------------------------------------------------------------------------------
// Mode 2
// ---------------------------------------------------------------------------------------------
struct LatentDatasetOptions {
    GridDims latentDims{16, 16, 16};
    std::vector<SceneParams> scenes{SceneParams{}};
    uint32_t warmupSteps = 0;
    uint32_t frames = 120;          // latent frames per scene
    uint32_t stepsPerFrame = 1;     // simulation steps per latent frame
    PressureSolver solver = PressureSolver::Pcg;
    uint32_t solverIterations = 60;
};

struct LatentTrainOptions {
    uint32_t latentDim = 32;
    uint32_t hiddenWidth = 64;
    uint32_t steps = 3000;
    uint32_t batchSize = 256;
    float learningRate = 1e-3f;
    float inputNoise = 0.02f;
    uint64_t seed = 99;
};

struct LatentTrainReport {
    TrainReport train;
    uint32_t snapshots = 0;
    uint32_t latentDim = 0;
    double pcaReconstructionError = 0.0; // relative L2 error of decode(encode(x)) over the snapshots
    double rolloutError = 0.0;           // relative L2 error of a free rollout of the first scene
};

// Simulates the scenes, builds the PCA basis and trains the stepper; fills the latent part of model.
[[nodiscard]] Result<LatentTrainReport> trainLatentModel(const LatentDatasetOptions& data,
                                                         const LatentTrainOptions& options, NfsModel& model,
                                                         const LogFn& log = {});

} // namespace cynfs::train
