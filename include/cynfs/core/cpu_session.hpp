// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// CpuNfsSession: the C++20 reference of the whole CyNFS pipeline (no Vulkan).
//
// Mode 1 (NeuralPressureProjection), one step of dt:
//   1. obstacles rasterised, sources injected (density, temperature, velocity), buoyancy and
//      optional vorticity confinement added to the faces;
//   2. MacCormack (or semi-Lagrangian) advection of U, V, W, density, temperature (RK2 backtrace,
//      min/max limiter), boundary conditions -> u*, d = div(u*);
//   3. pressure: Jacobi / Red-Black GS / PCG, or Neural = divergence pyramid + CyNNL MLP + Jacobi polish;
//   4. u = u* - grad(p), boundary conditions.
// Mode 2 (NeuralLatentFluid): z <- stepper(z, controls), decoded to density + cell velocity.

#pragma once

#include "cynfs/core/format.hpp"
#include "cynfs/core/grid.hpp"
#include "cynfs/core/pressure.hpp"
#include "cynfs/core/pyramid.hpp"

#include "cynnl/core/network.hpp"

#include <memory>
#include <span>
#include <vector>

namespace cynfs {

// Neural pressure prediction on the CPU (CyNNL CpuNetwork, EMA weights): p = q * s * K, then
// nothing else (the caller polishes). Keeps its scratch buffers between calls.
class CpuPressurePredictor {
public:
    CpuPressurePredictor() = default;
    // Returns s (divergence scale). p is written for every cell (0 in solid cells).
    float predict(const cynnl::CpuNetwork& net, const PressureModelInfo& info, const ObstacleField& obstacles,
                  const DomainBoundary& boundary, std::span<const float> div, std::span<float> p,
                  bool fp16Emulated = false, bool useEma = true);

    [[nodiscard]] const DivergencePyramid& pyramid() const noexcept { return pyramid_; }
    [[nodiscard]] std::span<const float> features() const noexcept { return features_; }

private:
    DivergencePyramid pyramid_;
    std::vector<float> features_;
    std::vector<float> q_;
};

struct CpuSessionDesc {
    GridDims dims{32, 32, 32};
    DomainBoundary boundary{};
    SimParams params{};
    SimMode mode = SimMode::NeuralPressureProjection;
    PressureSolver solver = PressureSolver::Pcg;
    uint32_t iterations = 60;        // Jacobi / Red-Black GS sweeps
    uint32_t polishIterations = 4;   // Neural: Jacobi polish sweeps
    PcgOptions pcg{};
    bool fp16Emulation = false;      // Neural / latent inference precision (match the GPU inline path)
};

class CpuNfsSession {
public:
    CpuNfsSession();
    ~CpuNfsSession();
    CpuNfsSession(CpuNfsSession&&) noexcept;
    CpuNfsSession& operator=(CpuNfsSession&&) noexcept;
    CpuNfsSession(const CpuNfsSession&) = delete;
    CpuNfsSession& operator=(const CpuNfsSession&) = delete;

    // `model` must outlive the session; required for PressureSolver::Neural and the latent mode.
    static Result<CpuNfsSession> create(const CpuSessionDesc& desc, const NfsModel* model = nullptr);

    // Scene, read by the next step. A refused value (InvalidArgument: NaN, infinity...) changes
    // nothing: the session keeps the previous one.
    Status setSources(std::span<const SourceDesc> sources);
    Status setObstacles(std::span<const ObstacleDesc> obstacles);
    Status setUserObstacleMask(std::span<const uint8_t> mask); // one value per cell, non-zero = solid; empty = none
    Status setBoundary(const DomainBoundary& boundary);
    Status setParams(const SimParams& params);
    [[nodiscard]] Status setSolver(PressureSolver solver, uint32_t iterations, uint32_t polishIterations);
    Status setLatentControls(const LatentControls& controls);

    // Back to the state create() gives: fields, pressure, latent code, statistics, time and frame.
    // The scene, the parameters, the solver and the model are kept.
    void reset();

    // One full step (mode 1 or 2). OutOfRange: the step is done, but its result is not usable (a field
    // is not finite, or the pressure solver diverged). Call reset(), or give a sound state back.
    Status step();
    // What step() checks at its end, for hosts that call the stages: OutOfRange when a value of the
    // state is NaN or infinite.
    [[nodiscard]] Status checkState() const;

    // Mode 1 stages (step() = beginStep + advect + prepareProjection + solvePressure + project + endStep).
    void beginStep();        // obstacles, sources, forces
    void advect();           // MacCormack / SL advection + boundary conditions -> u*
    void prepareProjection();// divergence of u*
    Status solvePressure();  // fills pressure()
    void project();          // u = u* - grad p, boundary conditions, statistics
    void endStep();          // advances time and frame counter

    [[nodiscard]] const FluidState& state() const noexcept;
    [[nodiscard]] FluidState& mutableState() noexcept;
    [[nodiscard]] const ObstacleField& obstacles() const noexcept;
    [[nodiscard]] const PoissonSystem& poisson() const noexcept;
    [[nodiscard]] const DomainBoundary& boundary() const noexcept;
    [[nodiscard]] const SimParams& params() const noexcept;
    [[nodiscard]] std::span<const float> divergence() const noexcept;
    [[nodiscard]] std::span<const float> pressure() const noexcept;
    [[nodiscard]] std::span<float> mutablePressure() noexcept;
    [[nodiscard]] const StepStats& lastStats() const noexcept;
    [[nodiscard]] double time() const noexcept; // sum of the dt of the steps
    [[nodiscard]] uint64_t frame() const noexcept;
    [[nodiscard]] const CpuSessionDesc& desc() const noexcept;

    // Mode 2
    [[nodiscard]] std::span<const float> latent() const noexcept;
    Status setLatent(std::span<const float> z); // InvalidArgument if too short or not finite
    [[nodiscard]] std::span<const float> cellVelocity() const noexcept; // mode 2 output (3 per cell)

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Advection of the whole state with the velocity of `src` (MAC, RK2 backtrace).
void advectState(const FluidState& src, FluidState& dst, const SimParams& params, FluidState& scratchHat,
                 FluidState& scratchTilde);
// Sources (scalars + face velocities) and body forces (buoyancy, vorticity confinement).
// InvalidArgument, `s` unchanged, when the sources cannot be used (validateSources).
Status applySourcesAndForces(FluidState& s, const ObstacleField& obstacles, std::span<const SourceDesc> sources,
                             const SimParams& params, std::vector<float>& vorticityScratch);

} // namespace cynfs
