// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// VkNfsSession: the CyNFS simulation on the GPU (Vulkan 1.3/1.4 + Slang), engine-agnostic.
//
// The session lives on a cynnl::vk::VkContext the host creates from its own device
// (cynnl::vk::ExternalVkContext -> VkContext::create) or from cynnl::vk::HeadlessHost. It never
// submits by itself in the record* API: the host records a step into its own command buffer
// (recordStep) next to its rendering, and reads the results directly from the device buffers
// (densityBuffer(), velocityBuffer()...). Synchronous helpers (step, upload/download) are provided
// for tools, tests and the benchmark.
//
// Mode 1 (NeuralPressureProjection), recordStep =
//   recordBeginStep         scene block (vkCmdUpdateBuffer), obstacle mask, Poisson stencil,
//                           vorticity, sources, buoyancy + confinement
//   recordAdvect            MacCormack (2 passes) / semi-Lagrangian of U, V, W, density, temperature,
//                           boundary conditions -> u*
//   recordPrepareProjection d = div u*, s = max |d| (atomic)
//   recordSolvePressure     Jacobi / Red-Black GS, or Neural = pyramid + nfs_pressure_nn
//                           (cynnlEvalInline) + Jacobi polish
//   recordProject           u = u* - grad p, boundary conditions, divergence after
// Mode 2 (NeuralLatentFluid): latent step (CyNNL stepper inline) + PCA decode + upsampling.
//
// All buffers are device-local storage buffers; the host keeps one session per simulation.
// PressureSolver::Pcg is the CPU reference only (CpuNfsSession) and is refused here.

#pragma once

#include "cynfs/core/format.hpp"
#include "cynfs/core/grid.hpp"
#include "cynfs/core/latent.hpp"
#include "cynfs/vk/gpu_types.hpp"
#include "cynfs/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"

#include <memory>
#include <type_traits>
#include <span>
#include <vector>

namespace cynfs::vk {

// How the neural pressure predictor is evaluated on the GPU.
enum class NeuralInferPath : uint32_t {
    Auto = 0, // Batch (fastest measured on every grid size, see README)
    Inline,   // nfs_pressure_nn: features + cynnlEvalInline fused per cell, no feature buffer
    Batch     // nfs_features -> VkNetwork::recordInfer (best CyNNL backend: CoopVec / CoopMat / FP16)
              // -> nfs_pressure_scatter; needs a [cells][8 L + 4] feature buffer
};

struct VkNfsSessionCreateInfo {
    GridDims dims{64, 64, 64};
    DomainBoundary boundary{};
    SimParams params{};
    SimMode mode = SimMode::NeuralPressureProjection;
    PressureSolver solver = PressureSolver::Jacobi;
    uint32_t iterations = 60;       // Jacobi / Red-Black GS sweeps
    uint32_t polishIterations = 4;  // Neural: Jacobi polish sweeps
    // Model whose networks the session evaluates (structure only: upload the weights with
    // uploadModel / recordUploadModel). Required for PressureSolver::Neural and the latent mode.
    const NfsModel* model = nullptr;
    bool useEmaWeights = true;
    const IShaderBinarySource* shaderSource = nullptr; // nullptr = embedded SPIR-V
    NeuralInferPath neuralPath = NeuralInferPath::Auto;
};

// Fields that can be read back.
enum class Field : uint32_t {
    U = 0,
    V,
    W,
    Density,
    Temperature,
    Pressure,
    Divergence,      // divergence of u* (before projection)
    DivergenceAfter, // divergence after projection
    CellVelocity,    // mode 2: 3 floats per cell
    SolidId          // uint32 per cell, bit-cast to float storage
};

class VkNfsSession {
public:
    VkNfsSession();
    ~VkNfsSession();
    VkNfsSession(VkNfsSession&&) noexcept;
    VkNfsSession& operator=(VkNfsSession&&) noexcept;
    VkNfsSession(const VkNfsSession&) = delete;
    VkNfsSession& operator=(const VkNfsSession&) = delete;

    static Result<VkNfsSession> create(const cynnl::vk::VkContext& ctx, const VkNfsSessionCreateInfo& info);

    // --- Model (weights of the pressure predictor / latent stepper, PCA tables) ---------------
    [[nodiscard]] uint64_t modelUploadStagingBytes() const noexcept;
    // Records the upload from a host-visible StagingRange of at least modelUploadStagingBytes().
    Status recordUploadModel(VkCommandBuffer cmd, const NfsModel& model, const cynnl::vk::StagingRange& staging);
    Status uploadModel(VkQueue queue, VkCommandPool pool, const NfsModel& model);

    // --- Scene (host state, captured by the next recordBeginStep) -----------------------------
    // A refused value (InvalidArgument: NaN, infinity...) changes nothing: the previous one is kept.
    Status setSources(std::span<const SourceDesc> sources);
    Status setObstacles(std::span<const ObstacleDesc> obstacles);
    Status setBoundary(const DomainBoundary& boundary);
    Status setParams(const SimParams& params);
    Status setLatentControls(const LatentControls& controls);
    Status setSolver(PressureSolver solver, uint32_t iterations, uint32_t polishIterations);
    // Host obstacle mask (non-zero = solid), uploaded synchronously; empty = none.
    Status uploadUserObstacleMask(VkQueue queue, VkCommandPool pool, std::span<const uint8_t> mask);

    // Back to the state create() gives (fields, pressure, latent code, time, frame); the scene, the
    // parameters, the solver and the model are kept. The device buffers are cleared by the next
    // recorded step (or uploadState): until then they hold the old state.
    void reset() noexcept;

    // --- Recording -------------------------------------------------------------------------------
    Status recordStep(VkCommandBuffer cmd);
    Status recordBeginStep(VkCommandBuffer cmd);
    Status recordAdvect(VkCommandBuffer cmd);
    Status recordPrepareProjection(VkCommandBuffer cmd);
    Status recordSolvePressure(VkCommandBuffer cmd);
    Status recordProject(VkCommandBuffer cmd);
    Status recordLatentStep(VkCommandBuffer cmd);
    void endStep() noexcept; // advances time / frame (recordStep calls it)

    // --- Synchronous helpers (one-shot command buffer, submit, wait) ---------------------------
    // step(): records `steps` steps, waits, then returns checkState().
    Status step(VkQueue queue, VkCommandPool pool, uint32_t steps = 1);
    // OutOfRange when a value of the state was NaN or infinite at the end of the last step submitted.
    // Call reset(), or uploadState(). Without waiting: copy statsBuffer() to the host with the step
    // and give it to checkStepStats().
    Status checkState(VkQueue queue, VkCommandPool pool) const;
    Status uploadState(VkQueue queue, VkCommandPool pool, const FluidState& state); // finite values only
    Status downloadState(VkQueue queue, VkCommandPool pool, FluidState& state) const;
    Status downloadField(VkQueue queue, VkCommandPool pool, Field field, std::vector<float>& out) const;
    Status setLatent(VkQueue queue, VkCommandPool pool, std::span<const float> z);
    Status downloadLatent(VkQueue queue, VkCommandPool pool, std::vector<float>& z) const;
    // Statistics of the last recorded step (max |div| before/after from the GPU atomics; rms and the
    // fluid cell count from a read-back of the divergence fields).
    Status readStats(VkQueue queue, VkCommandPool pool, StepStats& stats) const;

    // --- Device buffers (valid while the session lives; the current state after a step) -------
    [[nodiscard]] cynnl::vk::BufferSlice velocityBuffer(uint32_t component) const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice densityBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice temperatureBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice pressureBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice divergenceBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice solidBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice cellVelocityBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice statsBuffer() const noexcept; // GpuStepStats of the last step

    [[nodiscard]] const VkNfsSessionCreateInfo& desc() const noexcept;
    [[nodiscard]] const GridDims& dims() const noexcept;
    [[nodiscard]] double time() const noexcept; // sum of the dt of the steps
    [[nodiscard]] uint64_t frame() const noexcept;
    [[nodiscard]] const cynnl::vk::VkNetwork* pressureNetwork() const noexcept;
    [[nodiscard]] const cynnl::vk::VkNetwork* latentNetwork() const noexcept;
    [[nodiscard]] NeuralInferPath neuralInferPath() const noexcept; // resolved path (Inline / Batch)

    // Optional sub-stage timestamps of the neural pressure solve (bench / profiling): when set,
    // recordSolvePressure(Neural) writes kNeuralStageQueries timestamps starting at firstQuery:
    // start, after pyramid, after features (batch), after inference, after scatter (batch), after polish.
    static constexpr uint32_t kNeuralStageQueries = 6;
    void setNeuralStageProfiler(const cynnl::vk::VkTimestampProfiler* profiler, uint32_t firstQuery) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One-shot helper: allocates a primary command buffer from `pool`, records `fn`, submits to
// `queue` and waits (fence). Used by the synchronous helpers; handy for tools.
template <typename Fn>
Status submitOneShot(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, Fn&& fn);

Status submitOneShotImpl(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                         void (*record)(VkCommandBuffer, void*), void* user);

template <typename Fn>
Status submitOneShot(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, Fn&& fn) {
    return submitOneShotImpl(
        ctx, queue, pool, [](VkCommandBuffer cmd, void* u) { (*static_cast<std::remove_reference_t<Fn>*>(u))(cmd); },
        &fn);
}

} // namespace cynfs::vk
