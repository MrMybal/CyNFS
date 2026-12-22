// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 - NeuralLatentFluid: reduced dynamics for ambient effects.
//
//   state x (4 channels per latent cell: density / densityScale, u_c, v_c, w_c / velocityScale,
//            cell-centred, on the latent grid)          ->  z = B (x - mean)        (PCA, K values)
//   z_{t+1} = z_t + dStd * Stepper([z_t / zStd, controls])                         (CyNNL MLP)
//   decode  x = mean + B^T z on the latent grid, then trilinear upsampling to any output grid
//           (continuous field: density + cell-centred velocity).
//
// Controls (kLatentControlDim = 6, host-normalised): inflow strength (0..1), wind X, wind Z
// (cells / time unit), obstacle centre X, Y, Z as a fraction of the domain (0..1).

#pragma once

#include "cynfs/core/grid.hpp"

#include <array>
#include <span>
#include <vector>

namespace cynnl {
class CpuNetwork;
}

namespace cynfs {

inline constexpr uint32_t kLatentControlDim = 6u;
inline constexpr uint32_t kLatentChannels = 4u;
inline constexpr uint32_t kMaxLatentDim = 56u; // stepper input K + 6 <= 64 (CyNNL encoding limit)

struct LatentControls {
    float inflow = 1.0f;
    float windX = 0.0f;
    float windZ = 0.0f;
    float obstacleX = 0.5f;
    float obstacleY = 0.5f;
    float obstacleZ = 0.5f;

    [[nodiscard]] std::array<float, kLatentControlDim> values() const noexcept {
        return {inflow, windX, windZ, obstacleX, obstacleY, obstacleZ};
    }
};

[[nodiscard]] Status validateLatentControls(const LatentControls& controls); // InvalidArgument if not finite

struct LatentModelInfo {
    GridDims latentDims{16, 16, 16};
    uint32_t latentDim = 32;       // K
    float densityScale = 1.0f;
    float velocityScale = 1.0f;
    float clampMargin = 0.25f;     // z is clamped to [zMin - m (zMax - zMin), zMax + m (zMax - zMin)]
    float transitionDt = 0.0f;     // simulated time of one stepper transition (stepsPerFrame x dt of the
                                   // training); 0 = unknown (file of CyNFS 0.1): one transition per step
};

struct LatentBasis {
    uint32_t latentDim = 0;          // K
    uint64_t stateSize = 0;          // S = 4 * latent cells
    std::vector<float> mean;         // S
    std::vector<float> basis;        // K x S, row k = principal direction k (orthonormal rows)
    std::vector<float> eigenvalues;  // K (variance captured per component)
    std::vector<float> zMin, zMax;   // K, observed range
    std::vector<float> zStd;         // K, stepper input normalisation
    std::vector<float> dStd;         // K, stepper output normalisation (std of z_{t+1} - z_t)
};

// InvalidArgument when the basis cannot be used: sizes, values that are not finite, zStd <= 0,
// zMin > zMax, scales or margins out of range.
[[nodiscard]] Status validateLatent(const LatentModelInfo& info, const LatentBasis& basis);

// Number of learned transitions that a step of `dt` runs. `pending` holds the simulated time that
// waits for a full transition, from one step to the next: whatever the frame rate, the fluid moves at
// the speed it was trained at (at a high rate, some steps run no transition and z does not move).
// InvalidArgument, `pending` unchanged: dt asks for more than kMaxLatentTransitions.
inline constexpr uint32_t kMaxLatentTransitions = 64u;
[[nodiscard]] Result<uint32_t> latentTransitions(const LatentModelInfo& info, float dt, double& pending);

// Packs a fluid state living on the latent grid into x (S floats).
void packLatentState(const FluidState& s, float densityScale, float velocityScale, std::span<float> x);

// PCA of T snapshots (row-major [T][S]) through the T x T Gram matrix (Jacobi eigen-solver).
Status buildPcaBasis(std::span<const float> snapshots, uint32_t count, uint64_t stateSize, uint32_t latentDim,
                     LatentBasis& out);

void encodeLatent(const LatentBasis& b, std::span<const float> x, std::span<float> z);
void decodeLatent(const LatentBasis& b, std::span<const float> z, std::span<float> x);

// Decodes z on the latent grid then upsamples (trilinear, cell centres) to `outDims`:
// density (cells) and cell-centred velocity (3 floats per cell), de-normalised.
void decodeLatentToGrid(const LatentModelInfo& info, const LatentBasis& b, std::span<const float> z,
                        const GridDims& outDims, std::span<float> density, std::span<float> velocity3);

// Stepper input vector (K + kLatentControlDim floats).
void latentStepperInput(const LatentBasis& b, std::span<const float> z, const LatentControls& c,
                        std::span<float> in);
// One transition: z <- clamp(z + dStd * stepper(in)); a component whose update is not finite keeps its value
// (as the GPU kernel does). Uses the EMA weights (FP32 CPU reference or
// FP16-emulated to match the GPU inline path).
void latentStep(const cynnl::CpuNetwork& stepper, const LatentModelInfo& info, const LatentBasis& b,
                std::span<float> z, const LatentControls& c, bool fp16Emulated = false);

} // namespace cynfs
