// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// GPU training of the neural pressure predictor (CyNNL 0.4.0 Split Forward / Backward with a host
// loss computed in Slang). Same algorithm, sample sequence and batch cells as trainPressureModelCpu:
//   per step: features (nfs_features) -> q = MLP(features) with the master weights (recordInfer)
//             -> r = dn + K A q, dL/dq (nfs_loss_grad, 2 passes) -> batch gather (nfs_gather)
//             -> recordTrainForward(batch) -> recordTrainBackward(batch, dL/dq, gradScale = N / B).

#include "cynfs/train/trainer.hpp"
#include "report.hpp"

#if CYNFS_HAS_VK_HEADLESS
#include "cynfs/vk/kernels.hpp"
#include "cynfs/vk/vk_session.hpp"

#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/network.hpp"
#endif

#include <chrono>
#include <cmath>
#include <memory>

namespace cynfs::train {

#if !CYNFS_HAS_VK_HEADLESS

bool gpuTrainingAvailable() noexcept { return false; }

#else

using detail::finishReport;
using detail::fmt;
using cynnl::vk::BufferSlice;
using cynnl::vk::GpuBuffer;

bool gpuTrainingAvailable() noexcept {
    static const bool available = [] {
        auto h = cynnl::vk::HeadlessHost::create();
        return h.ok();
    }();
    return available;
}

namespace {

constexpr VkBufferUsageFlags kUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkMemoryPropertyFlags kHostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

Result<GpuBuffer> deviceBuffer(const cynnl::vk::VkContext& ctx, uint64_t bytes) {
    return GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u), kUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

Status upload(const cynnl::vk::HeadlessHost& host, const GpuBuffer& dst, const void* data, uint64_t bytes) {
    const auto& ctx = host.ctx();
    auto sb = GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMem);
    if (!sb.ok()) return sb.status();
    if (auto st = sb.value().uploadHost(data, bytes); !st.ok()) return st;
    return host.submitAndWait([&](VkCommandBuffer cmd) {
        VkBufferCopy c{0, 0, bytes};
        ctx.table().vkCmdCopyBuffer(cmd, sb.value().handle(), dst.handle(), 1, &c);
        ctx.barrierTransferToCompute(cmd);
    });
}

struct GpuSample {
    vk::GpuScene scene{};
    GpuBuffer pyrDiv, pyrSolid, qGT, stencil;
    uint32_t activeCells = 0;
};

} // namespace

Result<TrainReport> trainPressureModelGpu(const PressureDataset& data, const PressureTrainOptions& opt, NfsModel& model,
                                          const LogFn& log) {
    if (data.samples.empty() || opt.batchSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "trainPressureModelGpu: empty dataset or batch");
    }
    const GridDims dims = data.samples.front().dims;
    for (const PressureSample& s : data.samples) {
        if (s.dims != dims) {
            return Status::error(StatusCode::Unsupported, "trainPressureModelGpu: every sample must share one grid size");
        }
    }
    auto hostRes = cynnl::vk::HeadlessHost::create();
    if (!hostRes.ok()) return hostRes.status();
    const std::unique_ptr<cynnl::vk::HeadlessHost> host = std::move(hostRes.value());
    const cynnl::vk::VkContext& ctx = host->ctx();

    if (auto st = initPressureModel(data, opt, model); !st.ok()) return st;
    const float K = model.pressure.outputScale;
    const uint32_t L = opt.pyramidLevels;
    const uint32_t F = featureCount(L);
    const uint32_t N = static_cast<uint32_t>(dims.cellCount());
    const uint32_t B = std::min(opt.batchSize, N);
    const uint64_t T = makePyramidLayout(dims, L).totalCells;

    auto kr = vk::NfsKernels::create(ctx);
    if (!kr.ok()) return kr.status();
    vk::NfsKernels k = std::move(kr.value());

    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = model.pressureNet.config();
    nci.maxBatchSize = std::max(N, B);
    nci.maxInferBatchSize = N;
    nci.maxTrainBatchSize = B;
    nci.enableTraining = true;
    auto nr = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!nr.ok()) return nr.status();
    cynnl::vk::VkNetwork net = std::move(nr.value());
    if (auto st = net.uploadFromCpu(host->queue(), host->commandPool(), model.pressureNet); !st.ok()) return st;

    // Per-sample tensors, resident on the GPU (the pyramid level 0 is dn = d / s).
    std::vector<GpuSample> samples(data.samples.size());
    for (size_t i = 0; i < data.samples.size(); ++i) {
        const PressureSample& s = data.samples[i];
        const PreparedSample ps = prepareSample(s, L, K);
        GpuSample& g = samples[i];
        const auto scene = vk::makeGpuScene(dims, s.boundary, SimParams{}, L, {}, {}, false);
        if (!scene.ok()) return scene.status();
        g.scene = scene.value();
        std::vector<uint32_t> packed(N);
        for (uint32_t c = 0; c < N; ++c) {
            const CellStencil st = ps.poisson.stencils[c];
            packed[c] = st.fluidNeighbors | (st.diag << 8u);
            if (st.diag != 0u) ++g.activeCells;
        }
        for (auto* b : {&g.pyrDiv, &g.pyrSolid}) {
            auto r = deviceBuffer(ctx, T * 4u);
            if (!r.ok()) return r.status();
            *b = std::move(r.value());
        }
        for (auto* b : {&g.qGT, &g.stencil}) {
            auto r = deviceBuffer(ctx, uint64_t(N) * 4u);
            if (!r.ok()) return r.status();
            *b = std::move(r.value());
        }
        if (auto st = upload(*host, g.pyrDiv, ps.pyramid.divergence.data(), T * 4u); !st.ok()) return st;
        if (auto st = upload(*host, g.pyrSolid, ps.pyramid.solid.data(), T * 4u); !st.ok()) return st;
        if (auto st = upload(*host, g.qGT, ps.qGT.data(), uint64_t(N) * 4u); !st.ok()) return st;
        if (auto st = upload(*host, g.stencil, packed.data(), uint64_t(N) * 4u); !st.ok()) return st;
    }

    const uint64_t groups = vk::groupsFor(N);
    constexpr uint32_t kChunk = 25;
    GpuBuffer scene, features, q, r, grad, bIn, bGrad, partials;
    {
        const std::pair<GpuBuffer*, uint64_t> allocs[] = {
            {&scene, vk::kSceneBytes},      {&features, uint64_t(N) * F * 4u}, {&q, uint64_t(N) * 4u},
            {&r, uint64_t(N) * 4u},         {&grad, uint64_t(N) * 4u},         {&bIn, uint64_t(B) * F * 4u},
            {&bGrad, uint64_t(B) * 4u},     {&partials, uint64_t(kChunk) * groups * 8u}};
        for (const auto& [b, bytes] : allocs) {
            auto res = deviceBuffer(ctx, bytes);
            if (!res.ok()) return res.status();
            *b = std::move(res.value());
        }
    }
    auto readback = GpuBuffer::create(ctx, partials.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostMem);
    if (!readback.ok()) return readback.status();

    TrainReport rep{};
    rep.backend = "gpu";
    std::vector<PhysicsLossTerms> terms;
    std::vector<uint32_t> chosen;
    std::vector<float> part(size_t(kChunk) * groups * 2u);
    cynnl::Rng rng(opt.seed ^ 0xC0FFEEull); // same sample sequence as the CPU trainer
    const auto t0 = std::chrono::steady_clock::now();
    const BufferSlice grid = scene.slice(vk::kSceneGridOffset, sizeof(vk::GpuGrid));

    for (uint32_t first = 0; first < opt.steps; first += kChunk) {
        const uint32_t count = std::min(kChunk, opt.steps - first);
        chosen.resize(count);
        for (uint32_t j = 0; j < count; ++j) chosen[j] = rng.nextU32() % uint32_t(samples.size());
        Status rec = Status::success();
        auto st = host->submitAndWait([&](VkCommandBuffer cmd) {
            for (uint32_t j = 0; j < count && rec.ok(); ++j) {
                const uint32_t step = first + j;
                const GpuSample& s = samples[chosen[j]];
                ctx.barrierAllComputeTransfer(cmd);
                ctx.table().vkCmdUpdateBuffer(cmd, scene.handle(), 0, vk::kSceneBytes, &s.scene);
                ctx.barrierTransferToCompute(cmd);
                struct {
                    uint32_t F, pad0, pad1, pad2;
                } fpc{F, 0, 0, 0};
                const BufferSlice fb[] = {grid, s.pyrDiv.slice(), s.pyrSolid.slice(), features.slice()};
                if (!(rec = vk::recordKernel(cmd, k.features, fb, &fpc, sizeof(fpc), N)).ok()) return;
                ctx.barrierComputeToCompute(cmd);
                if (!(rec = net.recordInfer(cmd, features.slice(), q.slice(), N, /*useEma=*/false, 0)).ok()) return;
                ctx.barrierComputeToCompute(cmd);
                const float nf = float(std::max(1u, s.activeCells));
                for (uint32_t pass = 0; pass < 2; ++pass) {
                    struct {
                        uint32_t pass;
                        float K, cL2, cDiv;
                        uint32_t base, pad0, pad1, pad2;
                    } lpc{pass, K, 2.0f * opt.loss.l2Weight / nf, 2.0f * opt.loss.divergenceWeight * K / nf,
                          uint32_t(uint64_t(j) * groups * 2u), 0, 0, 0};
                    const BufferSlice lb[] = {grid,       s.stencil.slice(), q.slice(),    s.qGT.slice(),
                                              s.pyrDiv.slice(0, uint64_t(N) * 4u), r.slice(), grad.slice(),
                                              partials.slice()};
                    if (!(rec = vk::recordKernel(cmd, k.lossGrad, lb, &lpc, sizeof(lpc), N)).ok()) return;
                    ctx.barrierComputeToCompute(cmd);
                }
                struct {
                    uint32_t seed, batch, cells, F;
                } gpc{uint32_t(opt.seed) + step * 7919u, B, N, F};
                const BufferSlice gb[] = {features.slice(), grad.slice(), bIn.slice(), bGrad.slice()};
                if (!(rec = vk::recordKernel(cmd, k.gather, gb, &gpc, sizeof(gpc), B)).ok()) return;
                ctx.barrierComputeToCompute(cmd);
                if (!(rec = net.recordTrainForward(cmd, bIn.slice(), {}, B, 0)).ok()) return;
                ctx.barrierComputeToCompute(cmd);
                if (!(rec = net.recordTrainBackward(cmd, bIn.slice(), bGrad.slice(), B, 0, float(N) / float(B))).ok()) {
                    return;
                }
                ctx.barrierComputeToCompute(cmd);
            }
            ctx.barrierComputeToTransfer(cmd);
            VkBufferCopy c{0, 0, uint64_t(count) * groups * 8u};
            ctx.table().vkCmdCopyBuffer(cmd, partials.handle(), readback.value().handle(), 1, &c);
            ctx.barrierToHost(cmd);
        });
        if (!st.ok()) return st;
        if (!rec.ok()) return rec;
        if (auto rs = readback.value().downloadHost(part.data(), uint64_t(count) * groups * 8u); !rs.ok()) return rs;
        for (uint32_t j = 0; j < count; ++j) {
            double sl2 = 0.0, sdiv = 0.0;
            for (uint64_t g = 0; g < groups; ++g) {
                sl2 += part[(j * groups + g) * 2u + 0u];
                sdiv += part[(j * groups + g) * 2u + 1u];
            }
            const double nf = double(std::max(1u, samples[chosen[j]].activeCells));
            PhysicsLossTerms lt{};
            lt.l2 = sl2 / nf;
            lt.divergence = sdiv / nf;
            lt.total = double(opt.loss.l2Weight) * lt.l2 + double(opt.loss.divergenceWeight) * lt.divergence;
            terms.push_back(lt);
            rep.lossCurve.push_back(float(lt.total));
            const uint32_t step = first + j;
            if (log && (step % std::max(1u, opt.logEvery) == 0u || step + 1 == opt.steps)) {
                log("  [gpu] step " + std::to_string(step) + "  loss " + fmt(lt.total) + "  (L2 " + fmt(lt.l2) +
                    ", div " + fmt(lt.divergence) + ")");
            }
            if (!std::isfinite(lt.total)) {
                return Status::error(StatusCode::OutOfRange, "trainPressureModelGpu: non-finite loss");
            }
        }
    }
    if (auto st = net.downloadToCpu(host->queue(), host->commandPool(), model.pressureNet); !st.ok()) return st;
    model.hasPressure = true;
    rep.steps = opt.steps;
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    finishReport(rep, terms);
    return rep;
}

#endif

} // namespace cynfs::train
