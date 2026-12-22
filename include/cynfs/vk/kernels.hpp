// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// The CyNFS compute kernels (one ComputeKernel per program of programs.inc) and their binding
// tables. Shared by VkNfsSession and the GPU trainer; usable directly by engines that schedule
// the passes themselves. Every kernel is 1D (64 threads, cynnlLinearThreadIndex) and is dispatched
// with ComputeKernel::dispatchLinear.

#pragma once

#include "cynfs/vk/gpu_types.hpp"
#include "cynfs/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"

#include <array>

namespace cynfs::vk {

struct NfsKernels {
    cynnl::vk::ComputeKernel obstacles;      // grid, obstacles, userMask, solid
    cynnl::vk::ComputeKernel stencil;        // grid, solid, stencil
    cynnl::vk::ComputeKernel vorticity;      // grid, u, v, w, vort
    cynnl::vk::ComputeKernel inject;         // grid, sources, solid, density, temperature
    cynnl::vk::ComputeKernel forces;         // grid, sources, solid, density, temperature, vort, face | {comp}
    cynnl::vk::ComputeKernel advect;         // grid, u, v, w, {src, hat, tilde, dst} x 2 | {which, pass, sl, decay x 2}
    cynnl::vk::ComputeKernel boundary;       // grid, obstacles, solid, u, v, w, density, temperature | {comp}
    cynnl::vk::ComputeKernel divergence;     // grid, solid, u, v, w, div, stats, density, temperature | {slot}
    cynnl::vk::ComputeKernel jacobi;         // grid, stencil, div, pIn, pOut | {omega}
    cynnl::vk::ComputeKernel rbgs;           // grid, stencil, div, p | {color, omega}
    cynnl::vk::ComputeKernel project;        // grid, solid, p, face | {comp}
    cynnl::vk::ComputeKernel pyramidInit;    // grid, solid, div, stats, pyrDiv, pyrSolid | {slot}
    cynnl::vk::ComputeKernel pyramidDown;    // grid, pyrDiv, pyrSolid | {level}
    cynnl::vk::ComputeKernel pressureNn;     // grid, solid, stats, pyrDiv, pyrSolid, p, evalDesc, net[8] | {K, id, slot}
    cynnl::vk::ComputeKernel pressureScatter; // grid, solid, stats, q, p | {K, slot}
    cynnl::vk::ComputeKernel features;       // grid, pyrDiv, pyrSolid, features | {F}
    cynnl::vk::ComputeKernel lossGrad;       // grid, stencil, q, qGT, dn, r, grad, partials | {pass, K, cL2, cDiv, base}
    cynnl::vk::ComputeKernel gather;         // features, grad, batchIn, batchGrad | {seed, B, N, F}
    cynnl::vk::ComputeKernel latentStep;     // stats, z, evalDesc, net[8] | {K, id, margin, controls}
    cynnl::vk::ComputeKernel latentDecode;   // mean, basis, z, x | {S, K}
    cynnl::vk::ComputeKernel latentUpsample; // grid, x, density, velocity3 | {lnx, lny, lnz, dScale, vScale}

    static Result<NfsKernels> create(const cynnl::vk::VkContext& ctx, const IShaderBinarySource* source = nullptr);
};

inline constexpr uint32_t kKernelGroupSize = 64u;

[[nodiscard]] constexpr uint64_t groupsFor(uint64_t items) noexcept {
    return (items + kKernelGroupSize - 1u) / kKernelGroupSize;
}

// The 8 buffers of CynnlInlineBuffers for a network (inlineInferBindings), with `fallback` bound in
// place of a buffer the network does not have (CoopVec metadata when CoopVec is not active...).
[[nodiscard]] std::array<cynnl::vk::BufferSlice, 8> inlineNetworkBindings(const cynnl::vk::VkNetwork& net, bool useEma,
                                                                          const cynnl::vk::BufferSlice& fallback);

// Binds and dispatches `kernel` over `items` threads (BindingHint::Static: every buffer combination a
// session uses is fixed, so the descriptor sets are cached and never rewritten; no arena needed).
Status recordKernel(VkCommandBuffer cmd, cynnl::vk::ComputeKernel& kernel,
                    std::span<const cynnl::vk::BufferSlice> buffers, const void* pushConstants, uint32_t pushBytes,
                    uint64_t items);

} // namespace cynfs::vk
