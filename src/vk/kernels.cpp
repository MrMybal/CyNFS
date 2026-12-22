// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/vk/kernels.hpp"

#include "cynnl/vk/inline_eval.hpp"

#include <algorithm>
#include <string>

namespace cynfs::vk {

GpuGrid makeGpuGrid(const GridDims& dims, const DomainBoundary& boundary, const SimParams& params, uint32_t levels,
                    uint32_t obstacleCount, uint32_t sourceCount, bool userMask) {
    GpuGrid g{};
    g.nx = dims.nx;
    g.ny = dims.ny;
    g.nz = dims.nz;
    g.cellCount = static_cast<uint32_t>(dims.cellCount());
    g.openMask = boundary.openMask();
    g.inflowMask = boundary.inflowMask();
    g.obstacleCount = std::min(obstacleCount, kMaxObstacles);
    g.sourceCount = std::min(sourceCount, kMaxSources);
    g.inflowX = boundary.inflowVelocity.x;
    g.inflowY = boundary.inflowVelocity.y;
    g.inflowZ = boundary.inflowVelocity.z;
    g.dt = params.dt;
    g.buoyancyDensity = params.buoyancyDensity;
    g.buoyancyTemperature = params.buoyancyTemperature;
    g.ambientTemperature = params.ambientTemperature;
    g.vorticityEpsilon = params.vorticityEpsilon;
    // Same expressions as advectState (cpu) so the decay factors are bit-identical.
    g.decayVelocity = 1.0f / (1.0f + params.dt * params.velocityDissipation);
    g.decayDensity = 1.0f / (1.0f + params.dt * params.densityDissipation);
    g.decayTemperature = 1.0f / (1.0f + params.dt * params.temperatureDissipation);
    g.jacobiOmega = params.jacobiOmega;
    g.flags = (userMask ? kGpuFlagUserMask : 0u) | (params.vorticityEpsilon > 0.0f ? kGpuFlagConfinement : 0u);
    if (levels > 0u) {
        const PyramidLayout layout = makePyramidLayout(dims, levels);
        g.levels = layout.levels;
        for (uint32_t l = 0; l < layout.levels; ++l) {
            const auto& li = layout.info[l];
            g.levelDims[l] = {li.dims.nx, li.dims.ny, li.dims.nz, static_cast<uint32_t>(li.offset)};
        }
    }
    return g;
}

Result<GpuScene> makeGpuScene(const GridDims& dims, const DomainBoundary& boundary, const SimParams& params,
                              uint32_t levels, std::span<const ObstacleDesc> obstacles,
                              std::span<const SourceDesc> sources, bool userMask) {
    if (auto st = validateObstacles(obstacles); !st.ok()) return st;
    if (auto st = validateSources(sources); !st.ok()) return st;
    GpuScene s{};
    const uint32_t no = static_cast<uint32_t>(obstacles.size());
    const uint32_t ns = static_cast<uint32_t>(sources.size());
    s.grid = makeGpuGrid(dims, boundary, params, levels, no, ns, userMask);
    std::copy_n(obstacles.begin(), no, s.obstacles.begin());
    std::copy_n(sources.begin(), ns, s.sources.begin());
    return s;
}

namespace {

std::span<const uint32_t> resolveProgram(const IShaderBinarySource* src, std::string_view name) {
    if (src != nullptr) {
        const auto external = src->spirv(name);
        if (!external.empty()) return external;
    }
    return embeddedSpirv(name);
}

Status makeKernel(const cynnl::vk::VkContext& ctx, const IShaderBinarySource* src, std::string_view name,
                  uint32_t buffers, uint32_t pushBytes, cynnl::vk::ComputeKernel& out) {
    const auto spv = resolveProgram(src, name);
    if (spv.empty()) {
        return Status::error(StatusCode::Unsupported, "CyNFS: SPIR-V program not available: " + std::string(name));
    }
    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = spv;
    kd.entryPoint = "main";
    kd.storageBufferCount = buffers;
    kd.pushConstantBytes = pushBytes;
    kd.allowPushDescriptors = true;
    auto k = cynnl::vk::ComputeKernel::create(ctx, kd);
    if (!k.ok()) return k.status();
    out = std::move(k.value());
    return Status::success();
}

} // namespace

Status checkStepStats(const GpuStepStats& stats) {
    if (stats.nonFinite == 0u) return Status::success();
    return Status::error(StatusCode::OutOfRange, "VkNfsSession: the state has non-finite values (see reset())");
}

Result<NfsKernels> NfsKernels::create(const cynnl::vk::VkContext& ctx, const IShaderBinarySource* source) {
    NfsKernels k{};
    struct Entry {
        const char* name;
        uint32_t buffers;
        uint32_t pushBytes;
        cynnl::vk::ComputeKernel* dst;
    };
    const Entry entries[] = {
        {"nfs_obstacles", 4, 0, &k.obstacles},
        {"nfs_stencil", 3, 0, &k.stencil},
        {"nfs_vorticity", 5, 0, &k.vorticity},
        {"nfs_inject", 5, 0, &k.inject},
        {"nfs_forces", 7, 16, &k.forces},
        {"nfs_advect", 12, 20, &k.advect},
        {"nfs_boundary", 8, 16, &k.boundary},
        {"nfs_divergence", 9, 16, &k.divergence},
        {"nfs_jacobi", 5, 16, &k.jacobi},
        {"nfs_rbgs", 4, 16, &k.rbgs},
        {"nfs_project", 4, 16, &k.project},
        {"nfs_pyramid_init", 6, 16, &k.pyramidInit},
        {"nfs_pyramid_down", 3, 16, &k.pyramidDown},
        {"nfs_pressure_nn", 15, 16, &k.pressureNn},
        {"nfs_pressure_scatter", 5, 16, &k.pressureScatter},
        {"nfs_features", 4, 16, &k.features},
        {"nfs_loss_grad", 8, 32, &k.lossGrad},
        {"nfs_gather", 4, 16, &k.gather},
        {"nfs_latent_step", 11, 48, &k.latentStep},
        {"nfs_latent_decode", 4, 16, &k.latentDecode},
        {"nfs_latent_upsample", 4, 32, &k.latentUpsample},
    };
    for (const Entry& e : entries) {
        if (auto st = makeKernel(ctx, source, e.name, e.buffers, e.pushBytes, *e.dst); !st.ok()) return st;
    }
    return k;
}

std::array<cynnl::vk::BufferSlice, 8> inlineNetworkBindings(const cynnl::vk::VkNetwork& net, bool useEma,
                                                            const cynnl::vk::BufferSlice& fallback) {
    using B = cynnl::vk::InlineBinding;
    const auto b = cynnl::vk::inlineInferBindings(net, useEma);
    const B order[8] = {B::EncodingSlices, B::GridLevels, B::EncodingParamsFp16, B::MlpLayers,
                        B::MlpFp16,        B::CoopLayers, B::CoopWeights,        B::CoopBiases};
    std::array<cynnl::vk::BufferSlice, 8> out{};
    for (size_t i = 0; i < 8; ++i) {
        const cynnl::vk::BufferSlice s = b[order[i]];
        out[i] = s.valid() ? s : fallback;
    }
    return out;
}

Status recordKernel(VkCommandBuffer cmd, cynnl::vk::ComputeKernel& kernel,
                    std::span<const cynnl::vk::BufferSlice> buffers, const void* pushConstants, uint32_t pushBytes,
                    uint64_t items) {
    if (items == 0u) return Status::success();
    if (auto st = kernel.bind(cmd, buffers, pushConstants, pushBytes, nullptr, cynnl::vk::BindingHint::Static);
        !st.ok()) {
        return Status::error(st.code, st.message + " (kernel expects " + std::to_string(kernel.storageBufferCount()) +
                                          " buffers, got " + std::to_string(buffers.size()) + ")");
    }
    kernel.dispatchLinear(cmd, groupsFor(items));
    return Status::success();
}

} // namespace cynfs::vk
