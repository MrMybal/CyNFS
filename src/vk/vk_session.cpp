// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/vk/vk_session.hpp"

#include "cynfs/core/pressure.hpp"
#include "cynfs/vk/kernels.hpp"

#include "cynnl/vk/inline_eval.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <optional>

namespace cynfs::vk {

using cynnl::vk::BufferSlice;
using cynnl::vk::GpuBuffer;

// ---------------------------------------------------------------------------
// One-shot submission
// ---------------------------------------------------------------------------
Status submitOneShotImpl(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                         void (*record)(VkCommandBuffer, void*), void* user) {
    const auto& t = ctx.table();
    const VkDevice dev = ctx.device();
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (VkResult r = t.vkAllocateCommandBuffers(dev, &ai, &cmd); r != VK_SUCCESS) {
        return Status::deviceError(static_cast<int32_t>(r), "CyNFS: vkAllocateCommandBuffers failed");
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    t.vkBeginCommandBuffer(cmd, &bi);
    record(cmd, user);
    t.vkEndCommandBuffer(cmd);
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VkResult r = t.vkCreateFence(dev, &fi, ctx.allocationCallbacks(), &fence);
    if (r == VK_SUCCESS) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        r = t.vkQueueSubmit(queue, 1, &si, fence);
        if (r == VK_SUCCESS) r = t.vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        t.vkDestroyFence(dev, fence, ctx.allocationCallbacks());
    }
    t.vkFreeCommandBuffers(dev, pool, 1, &cmd);
    if (r != VK_SUCCESS) return Status::deviceError(static_cast<int32_t>(r), "CyNFS: one-shot submission failed");
    return Status::success();
}

namespace {

constexpr VkBufferUsageFlags kDeviceUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkBufferUsageFlags kStagingUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkMemoryPropertyFlags kHostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

constexpr uint32_t kFieldU = 0, kFieldV = 1, kFieldW = 2, kFieldDensity = 3, kFieldTemperature = 4;
constexpr uint32_t kStatBefore = 0, kStatAfter = 1; // words of GpuStepStats

uint64_t align256(uint64_t v) { return (v + 255u) & ~uint64_t(255u); }

Status makeDeviceBuffer(const cynnl::vk::VkContext& ctx, uint64_t bytes, GpuBuffer& out) {
    auto r = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u), kDeviceUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!r.ok()) return r.status();
    out = std::move(r.value());
    return Status::success();
}

struct PcComp {
    uint32_t comp, pad0, pad1, pad2;
};

} // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
struct VkNfsSession::Impl {
    cynnl::vk::VkContext ctx{};
    VkNfsSessionCreateInfo desc{};
    NfsKernels k{};
    GridDims dims{};
    uint32_t cellCount = 0;
    std::array<uint32_t, 5> fieldCount{};

    std::array<std::array<GpuBuffer, 5>, 2> fields{};
    uint32_t cur = 0;
    std::array<GpuBuffer, 5> hat{}, tilde{};
    GpuBuffer solid, stencil, vort, userMask, div, divAfter, pyrDiv, pyrSolid, stats, scene, dummy;
    std::array<GpuBuffer, 2> p{};
    uint32_t pCur = 0;
    uint32_t levels = kDefaultPyramidLevels;
    uint64_t pyramidCells = 0;

    // Mode 1 neural
    bool hasPressure = false;
    PressureModelInfo pressureInfo{};
    std::optional<cynnl::vk::VkNetwork> pressureNet;
    NeuralInferPath neuralPath = NeuralInferPath::Batch;
    const cynnl::vk::VkTimestampProfiler* stageProf = nullptr;
    uint32_t stageQuery = 0;
    void stamp(VkCommandBuffer cmd, uint32_t i) const {
        if (stageProf != nullptr) stageProf->writeTimestamp(cmd, stageQuery + i);
    }
    GpuBuffer features, q; // batch path
    cynnl::vk::InlineEvalDescBuffer pressureDesc;

    // Mode 2
    bool hasLatent = false;
    LatentModelInfo latentInfo{};
    uint32_t latentK = 0;
    uint64_t latentS = 0;
    std::optional<cynnl::vk::VkNetwork> stepper;
    cynnl::vk::InlineEvalDescBuffer stepperDesc;
    GpuBuffer latentMean, latentBasis, latentStats, latentZ, latentX, cellVel;
    double latentPending = 0.0;  // see latentTransitions
    std::vector<float> latentZ0; // code of the empty state, written back after reset()

    // Host scene
    std::vector<SourceDesc> sources;
    std::vector<ObstacleDesc> obstacles;
    bool userMaskSet = false;
    LatentControls controls{};
    bool pendingInit = true;
    bool pendingLatentInit = false;
    double time = 0.0;
    uint64_t frame = 0;

    BufferSlice grid() const { return scene.slice(kSceneGridOffset, sizeof(GpuGrid)); }
    BufferSlice obstacleSlice() const { return scene.slice(kSceneObstacleOffset, sizeof(ObstacleDesc) * kMaxObstacles); }
    BufferSlice sourceSlice() const { return scene.slice(kSceneSourceOffset, sizeof(SourceDesc) * kMaxSources); }
    BufferSlice f(uint32_t which) const { return fields[cur][which].slice(); }

    void barrier(VkCommandBuffer cmd) const { ctx.barrierComputeToCompute(cmd); }

    Status run(VkCommandBuffer cmd, cynnl::vk::ComputeKernel& kernel, std::initializer_list<BufferSlice> bufs,
               const void* pc, uint32_t pcBytes, uint64_t items) {
        return recordKernel(cmd, kernel, std::span<const BufferSlice>(bufs.begin(), bufs.size()), pc, pcBytes, items);
    }

    void fillFloat(VkCommandBuffer cmd, const GpuBuffer& b, float value) const {
        ctx.table().vkCmdFillBuffer(cmd, b.handle(), 0, VK_WHOLE_SIZE, std::bit_cast<uint32_t>(value));
    }

    void recordInit(VkCommandBuffer cmd) {
        if (!pendingInit) return;
        ctx.barrierAllComputeTransfer(cmd);
        // One fill per buffer: two would need a barrier in between.
        const float u0 = desc.boundary.faces[0] == BoundaryType::Inflow ? desc.boundary.inflowVelocity.x : 0.0f;
        for (uint32_t s = 0; s < 2; ++s) {
            for (uint32_t fi = 0; fi < 5; ++fi) {
                fillFloat(cmd, fields[s][fi], s == cur && fi == kFieldU ? u0 : 0.0f);
            }
        }
        fillFloat(cmd, p[0], 0.0f);
        fillFloat(cmd, p[1], 0.0f);
        fillFloat(cmd, stats, 0.0f);
        if (hasLatent) fillFloat(cmd, cellVel, 0.0f);
        if (pendingLatentInit && !latentZ0.empty()) {
            ctx.table().vkCmdUpdateBuffer(cmd, latentZ.handle(), 0, latentZ0.size() * sizeof(float), latentZ0.data());
        }
        pendingInit = false;
        pendingLatentInit = false;
    }

    Status recordScene(VkCommandBuffer cmd) {
        const uint32_t lv = (desc.mode == SimMode::NeuralPressureProjection) ? levels : 0u;
        const auto sc = makeGpuScene(dims, desc.boundary, desc.params, lv, obstacles, sources, userMaskSet);
        if (!sc.ok()) return sc.status();
        ctx.barrierAllComputeTransfer(cmd);
        ctx.table().vkCmdUpdateBuffer(cmd, scene.handle(), 0, kSceneBytes, &sc.value());
        ctx.table().vkCmdFillBuffer(cmd, stats.handle(), 0, VK_WHOLE_SIZE, 0u);
        ctx.barrierTransferToCompute(cmd);
        return Status::success();
    }

    Status recordJacobi(VkCommandBuffer cmd, uint32_t iterations) {
        struct {
            float omega;
            uint32_t pad0, pad1, pad2;
        } pc{desc.params.jacobiOmega, 0, 0, 0};
        for (uint32_t i = 0; i < iterations; ++i) {
            const uint32_t a = pCur, b = 1u - pCur;
            if (auto st = run(cmd, k.jacobi, {grid(), stencil.slice(), div.slice(), p[a].slice(), p[b].slice()}, &pc,
                              sizeof(pc), cellCount);
                !st.ok()) {
                return st;
            }
            barrier(cmd);
            pCur = b;
        }
        return Status::success();
    }

    void recordClearPressure(VkCommandBuffer cmd) {
        ctx.barrierComputeToTransfer(cmd);
        fillFloat(cmd, p[0], 0.0f);
        ctx.barrierTransferToCompute(cmd);
        pCur = 0;
    }
};

VkNfsSession::VkNfsSession() = default;
VkNfsSession::~VkNfsSession() = default;
VkNfsSession::VkNfsSession(VkNfsSession&&) noexcept = default;
VkNfsSession& VkNfsSession::operator=(VkNfsSession&&) noexcept = default;

Result<VkNfsSession> VkNfsSession::create(const cynnl::vk::VkContext& ctx, const VkNfsSessionCreateInfo& info) {
    if (!ctx.valid()) return Status::error(StatusCode::InvalidArgument, "VkNfsSession::create: invalid VkContext");
    if (auto st = validateDims(info.dims); !st.ok()) return st;
    if (auto st = validateBoundary(info.boundary); !st.ok()) return st;
    if (auto st = validateParams(info.params); !st.ok()) return st;
    const NfsModel* model = info.model;
    if (info.mode == SimMode::NeuralPressureProjection) {
        if (info.solver == PressureSolver::Pcg) {
            return Status::error(StatusCode::Unsupported,
                                 "VkNfsSession: PCG is the CPU reference solver (CpuNfsSession) only");
        }
        if (info.solver == PressureSolver::Neural && (model == nullptr || !model->hasPressure)) {
            return Status::error(StatusCode::InvalidArgument, "VkNfsSession: the neural solver needs a pressure model");
        }
    } else if (model == nullptr || !model->hasLatent) {
        return Status::error(StatusCode::InvalidArgument, "VkNfsSession: the latent mode needs a latent model");
    }

    auto impl = std::make_unique<Impl>();
    Impl& m = *impl;
    m.ctx = ctx;
    m.desc = info;
    m.desc.model = nullptr;
    m.dims = info.dims;
    m.cellCount = static_cast<uint32_t>(info.dims.cellCount());
    m.fieldCount = {static_cast<uint32_t>(info.dims.uCount()), static_cast<uint32_t>(info.dims.vCount()),
                    static_cast<uint32_t>(info.dims.wCount()), m.cellCount, m.cellCount};

    auto kr = NfsKernels::create(ctx, info.shaderSource);
    if (!kr.ok()) return kr.status();
    m.k = std::move(kr.value());

    auto mk = [&](uint64_t bytes, GpuBuffer& b) { return makeDeviceBuffer(ctx, bytes, b); };
    for (uint32_t s = 0; s < 2; ++s) {
        for (uint32_t fi = 0; fi < 5; ++fi) {
            if (auto st = mk(uint64_t(m.fieldCount[fi]) * 4u, m.fields[s][fi]); !st.ok()) return st;
        }
    }
    const uint64_t cellBytes = uint64_t(m.cellCount) * 4u;
    if (info.mode == SimMode::NeuralPressureProjection) {
        for (uint32_t fi = 0; fi < 5; ++fi) {
            if (auto st = mk(uint64_t(m.fieldCount[fi]) * 4u, m.hat[fi]); !st.ok()) return st;
            if (auto st = mk(uint64_t(m.fieldCount[fi]) * 4u, m.tilde[fi]); !st.ok()) return st;
        }
        if (auto st = mk(cellBytes * 4u, m.vort); !st.ok()) return st;
        if (auto st = mk(cellBytes, m.stencil); !st.ok()) return st;
        if (auto st = mk(cellBytes, m.div); !st.ok()) return st;
        if (auto st = mk(cellBytes, m.divAfter); !st.ok()) return st;
        if (auto st = mk(cellBytes, m.p[0]); !st.ok()) return st;
        if (auto st = mk(cellBytes, m.p[1]); !st.ok()) return st;
        if (model != nullptr && model->hasPressure) m.levels = model->pressure.pyramidLevels;
        m.pyramidCells = makePyramidLayout(m.dims, m.levels).totalCells;
        if (auto st = mk(m.pyramidCells * 4u, m.pyrDiv); !st.ok()) return st;
        if (auto st = mk(m.pyramidCells * 4u, m.pyrSolid); !st.ok()) return st;
    } else {
        if (auto st = mk(cellBytes, m.p[0]); !st.ok()) return st;
        if (auto st = mk(cellBytes, m.p[1]); !st.ok()) return st;
    }
    if (auto st = mk(cellBytes, m.solid); !st.ok()) return st;
    if (auto st = mk(cellBytes, m.userMask); !st.ok()) return st;
    if (auto st = mk(64u, m.stats); !st.ok()) return st;
    if (auto st = mk(256u, m.dummy); !st.ok()) return st;
    {
        auto r = GpuBuffer::create(ctx, kSceneBytes, kDeviceUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        m.scene = std::move(r.value());
    }

    // Networks (structure from the model; weights uploaded by uploadModel / recordUploadModel).
    if (info.mode == SimMode::NeuralPressureProjection && model != nullptr && model->hasPressure) {
        m.neuralPath = info.neuralPath == NeuralInferPath::Inline ? NeuralInferPath::Inline : NeuralInferPath::Batch;
        const bool batch = m.neuralPath == NeuralInferPath::Batch;
        cynnl::vk::VkNetworkCreateInfo nci{};
        nci.config = model->pressureNet.config();
        nci.maxBatchSize = batch ? m.cellCount : 1024u;
        nci.maxInferBatchSize = nci.maxBatchSize;
        // Batch: CyNNL picks its fastest inference backend for the device (CoopVec / CoopMat / FP16).
        nci.inferBackend = batch ? cynnl::ExecutionBackend::Auto : cynnl::ExecutionBackend::GpuFp16;
        nci.enableTraining = false;
        if (batch) {
            const uint32_t F = featureCount(m.levels);
            if (auto st = mk(cellBytes * F, m.features); !st.ok()) return st;
            if (auto st = mk(cellBytes, m.q); !st.ok()) return st;
        }
        auto nr = cynnl::vk::VkNetwork::create(ctx, nci);
        if (!nr.ok()) return nr.status();
        m.pressureNet.emplace(std::move(nr.value()));
        auto dr = cynnl::vk::InlineEvalDescBuffer::create(ctx, *m.pressureNet, info.useEmaWeights);
        if (!dr.ok()) return dr.status();
        m.pressureDesc = std::move(dr.value());
        m.hasPressure = true;
        m.pressureInfo = model->pressure;
    }
    if (info.mode == SimMode::NeuralLatentFluid) {
        cynnl::vk::VkNetworkCreateInfo nci{};
        nci.config = model->stepper.config();
        nci.maxBatchSize = 64;
        nci.maxInferBatchSize = 64;
        nci.inferBackend = cynnl::ExecutionBackend::GpuFp16;
        nci.enableTraining = false;
        auto nr = cynnl::vk::VkNetwork::create(ctx, nci);
        if (!nr.ok()) return nr.status();
        m.stepper.emplace(std::move(nr.value()));
        auto dr = cynnl::vk::InlineEvalDescBuffer::create(ctx, *m.stepper, info.useEmaWeights);
        if (!dr.ok()) return dr.status();
        m.stepperDesc = std::move(dr.value());
        m.hasLatent = true;
        m.latentInfo = model->latent;
        m.latentK = model->basis.latentDim;
        m.latentS = model->basis.stateSize;
        if (m.latentK == 0u || m.latentK > kMaxLatentDim || m.latentS != uint64_t(kLatentChannels) * m.latentInfo.latentDims.cellCount()) {
            return Status::error(StatusCode::InvalidArgument, "VkNfsSession: inconsistent latent model");
        }
        if (auto st = mk(m.latentS * 4u, m.latentMean); !st.ok()) return st;
        if (auto st = mk(m.latentS * m.latentK * 4u, m.latentBasis); !st.ok()) return st;
        if (auto st = mk(uint64_t(m.latentK) * 16u, m.latentStats); !st.ok()) return st;
        if (auto st = mk(uint64_t(m.latentK) * 4u, m.latentZ); !st.ok()) return st;
        if (auto st = mk(m.latentS * 4u, m.latentX); !st.ok()) return st;
        if (auto st = mk(cellBytes * 3u, m.cellVel); !st.ok()) return st;
    }

    VkNfsSession s;
    s.impl_ = std::move(impl);
    return s;
}

// ---------------------------------------------------------------------------
// Model upload
// ---------------------------------------------------------------------------
namespace {

struct LatentTables {
    std::vector<float> stats; // [zMin K][zMax K][zStd K][dStd K]
    std::vector<float> z0;
};

LatentTables makeLatentTables(const LatentBasis& b) {
    LatentTables t;
    const uint32_t K = b.latentDim;
    t.stats.resize(size_t(K) * 4u);
    std::copy(b.zMin.begin(), b.zMin.begin() + K, t.stats.begin());
    std::copy(b.zMax.begin(), b.zMax.begin() + K, t.stats.begin() + K);
    std::copy(b.zStd.begin(), b.zStd.begin() + K, t.stats.begin() + 2 * K);
    std::copy(b.dStd.begin(), b.dStd.begin() + K, t.stats.begin() + 3 * K);
    t.z0.assign(K, 0.0f);
    std::vector<float> zero(b.stateSize, 0.0f);
    encodeLatent(b, zero, t.z0);
    return t;
}

} // namespace

uint64_t VkNfsSession::modelUploadStagingBytes() const noexcept {
    if (!impl_) return 0;
    const Impl& m = *impl_;
    uint64_t bytes = 0;
    if (m.pressureNet) bytes += align256(m.pressureNet->uploadStagingBytes());
    if (m.stepper) {
        bytes += align256(m.stepper->uploadStagingBytes());
        bytes += align256(m.latentS * 4u) + align256(m.latentS * m.latentK * 4u) + align256(uint64_t(m.latentK) * 16u) +
                 align256(uint64_t(m.latentK) * 4u);
    }
    return bytes;
}

Status VkNfsSession::recordUploadModel(VkCommandBuffer cmd, const NfsModel& model,
                                       const cynnl::vk::StagingRange& staging) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNfsSession: uninitialized");
    Impl& m = *impl_;
    if (auto st = validateModel(model); !st.ok()) return st;
    if (staging.mapped == nullptr || staging.buffer.size < modelUploadStagingBytes()) {
        return Status::error(StatusCode::InvalidArgument, "recordUploadModel: staging range too small or not mapped");
    }
    uint64_t off = 0;
    auto sub = [&](uint64_t bytes) {
        cynnl::vk::StagingRange r{};
        r.buffer = {staging.buffer.buffer, staging.buffer.offset + off, bytes,
                    staging.buffer.address ? staging.buffer.address + off : 0};
        r.mapped = static_cast<uint8_t*>(staging.mapped) + off;
        off += align256(bytes);
        return r;
    };
    auto copyTo = [&](const GpuBuffer& dst, const void* src, uint64_t bytes) {
        const cynnl::vk::StagingRange r = sub(bytes);
        std::memcpy(r.mapped, src, bytes);
        VkBufferCopy c{r.buffer.offset, 0, bytes};
        m.ctx.table().vkCmdCopyBuffer(cmd, r.buffer.buffer, dst.handle(), 1, &c);
    };
    if (m.pressureNet) {
        if (!model.hasPressure || model.pressureNet.inputDim() != m.pressureNet->inputDim()) {
            return Status::error(StatusCode::InvalidArgument, "recordUploadModel: pressure model does not match the session");
        }
        if (auto st = m.pressureNet->recordUploadFromCpu(cmd, model.pressureNet, sub(m.pressureNet->uploadStagingBytes()));
            !st.ok()) {
            return st;
        }
        m.pressureInfo = model.pressure;
    }
    if (m.stepper) {
        if (!model.hasLatent || model.basis.latentDim != m.latentK || model.basis.stateSize != m.latentS) {
            return Status::error(StatusCode::InvalidArgument, "recordUploadModel: latent model does not match the session");
        }
        if (auto st = m.stepper->recordUploadFromCpu(cmd, model.stepper, sub(m.stepper->uploadStagingBytes())); !st.ok()) {
            return st;
        }
        const LatentTables t = makeLatentTables(model.basis);
        m.ctx.barrierAllComputeTransfer(cmd);
        copyTo(m.latentMean, model.basis.mean.data(), m.latentS * 4u);
        copyTo(m.latentBasis, model.basis.basis.data(), m.latentS * m.latentK * 4u);
        copyTo(m.latentStats, t.stats.data(), uint64_t(m.latentK) * 16u);
        copyTo(m.latentZ, t.z0.data(), uint64_t(m.latentK) * 4u);
        m.latentZ0 = t.z0;
        m.latentPending = 0.0;
        m.latentInfo = model.latent;
    }
    m.ctx.barrierTransferToCompute(cmd);
    if (m.pressureNet) {
        if (auto st = m.pressureDesc.update(*m.pressureNet, m.desc.useEmaWeights); !st.ok()) return st;
    }
    if (m.stepper) {
        if (auto st = m.stepperDesc.update(*m.stepper, m.desc.useEmaWeights); !st.ok()) return st;
    }
    return Status::success();
}

namespace {

Status uploadBytes(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, const GpuBuffer& dst,
                   const void* data, uint64_t bytes);

} // namespace

Status VkNfsSession::uploadModel(VkQueue queue, VkCommandPool pool, const NfsModel& model) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNfsSession: uninitialized");
    Impl& m = *impl_;
    if (auto st = validateModel(model); !st.ok()) return st;
    if (m.pressureNet) {
        if (!model.hasPressure || model.pressureNet.inputDim() != m.pressureNet->inputDim()) {
            return Status::error(StatusCode::InvalidArgument, "uploadModel: pressure model does not match the session");
        }
        if (auto st = m.pressureNet->uploadFromCpu(queue, pool, model.pressureNet); !st.ok()) return st;
        if (auto st = m.pressureDesc.update(*m.pressureNet, m.desc.useEmaWeights); !st.ok()) return st;
        m.pressureInfo = model.pressure;
    }
    if (m.stepper) {
        if (!model.hasLatent || model.basis.latentDim != m.latentK || model.basis.stateSize != m.latentS) {
            return Status::error(StatusCode::InvalidArgument, "uploadModel: latent model does not match the session");
        }
        if (auto st = m.stepper->uploadFromCpu(queue, pool, model.stepper); !st.ok()) return st;
        if (auto st = m.stepperDesc.update(*m.stepper, m.desc.useEmaWeights); !st.ok()) return st;
        const LatentTables t = makeLatentTables(model.basis);
        if (auto st = uploadBytes(m.ctx, queue, pool, m.latentMean, model.basis.mean.data(), m.latentS * 4u); !st.ok()) {
            return st;
        }
        if (auto st = uploadBytes(m.ctx, queue, pool, m.latentBasis, model.basis.basis.data(), m.latentS * m.latentK * 4u);
            !st.ok()) {
            return st;
        }
        if (auto st = uploadBytes(m.ctx, queue, pool, m.latentStats, t.stats.data(), uint64_t(m.latentK) * 16u); !st.ok()) {
            return st;
        }
        if (auto st = uploadBytes(m.ctx, queue, pool, m.latentZ, t.z0.data(), uint64_t(m.latentK) * 4u); !st.ok()) {
            return st;
        }
        m.latentZ0 = t.z0;
        m.latentPending = 0.0;
        m.latentInfo = model.latent;
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------
Status VkNfsSession::setSources(std::span<const SourceDesc> s) {
    if (auto st = validateSources(s); !st.ok()) return st;
    impl_->sources.assign(s.begin(), s.end());
    return Status::success();
}
Status VkNfsSession::setObstacles(std::span<const ObstacleDesc> o) {
    if (auto st = validateObstacles(o); !st.ok()) return st;
    impl_->obstacles.assign(o.begin(), o.end());
    return Status::success();
}
Status VkNfsSession::setBoundary(const DomainBoundary& b) {
    if (auto st = validateBoundary(b); !st.ok()) return st;
    impl_->desc.boundary = b;
    return Status::success();
}
Status VkNfsSession::setParams(const SimParams& p) {
    if (auto st = validateParams(p); !st.ok()) return st;
    impl_->desc.params = p;
    return Status::success();
}
Status VkNfsSession::setLatentControls(const LatentControls& c) {
    if (auto st = validateLatentControls(c); !st.ok()) return st;
    impl_->controls = c;
    return Status::success();
}

void VkNfsSession::reset() noexcept {
    impl_->pendingInit = true;
    impl_->pendingLatentInit = impl_->hasLatent;
    impl_->latentPending = 0.0;
    impl_->time = 0.0;
    impl_->frame = 0;
}

Status VkNfsSession::setSolver(PressureSolver solver, uint32_t iterations, uint32_t polish) {
    if (solver == PressureSolver::Pcg) {
        return Status::error(StatusCode::Unsupported, "setSolver: PCG is CPU-only (CpuNfsSession)");
    }
    if (solver == PressureSolver::Neural && !impl_->hasPressure) {
        return Status::error(StatusCode::InvalidArgument, "setSolver: the neural solver needs a pressure model");
    }
    impl_->desc.solver = solver;
    impl_->desc.iterations = iterations;
    impl_->desc.polishIterations = polish;
    return Status::success();
}

namespace {

Status uploadBytes(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, const GpuBuffer& dst,
                   const void* data, uint64_t bytes) {
    auto sb = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u), kStagingUsage, kHostMem);
    if (!sb.ok()) return sb.status();
    GpuBuffer staging = std::move(sb.value());
    if (auto st = staging.uploadHost(data, bytes); !st.ok()) return st;
    return submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
        ctx.barrierAllComputeTransfer(cmd);
        VkBufferCopy c{0, 0, bytes};
        ctx.table().vkCmdCopyBuffer(cmd, staging.handle(), dst.handle(), 1, &c);
        ctx.barrierTransferToCompute(cmd);
    });
}

Status downloadBytes(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, const GpuBuffer& src,
                     void* data, uint64_t bytes) {
    auto sb = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u), kStagingUsage, kHostMem);
    if (!sb.ok()) return sb.status();
    GpuBuffer staging = std::move(sb.value());
    if (auto st = submitOneShot(ctx, queue, pool,
                                [&](VkCommandBuffer cmd) {
                                    ctx.barrierAllComputeTransfer(cmd);
                                    VkBufferCopy c{0, 0, bytes};
                                    ctx.table().vkCmdCopyBuffer(cmd, src.handle(), staging.handle(), 1, &c);
                                    ctx.barrierToHost(cmd);
                                });
        !st.ok()) {
        return st;
    }
    return staging.downloadHost(data, bytes);
}

} // namespace

Status VkNfsSession::uploadUserObstacleMask(VkQueue queue, VkCommandPool pool, std::span<const uint8_t> mask) {
    Impl& m = *impl_;
    if (mask.empty()) {
        m.userMaskSet = false;
        return Status::success();
    }
    if (mask.size() < m.cellCount) {
        return Status::error(StatusCode::InvalidArgument, "uploadUserObstacleMask: mask smaller than the grid");
    }
    std::vector<uint32_t> ids(m.cellCount);
    for (uint32_t c = 0; c < m.cellCount; ++c) ids[c] = mask[c] != 0u ? 1u : 0u;
    if (auto st = uploadBytes(m.ctx, queue, pool, m.userMask, ids.data(), uint64_t(m.cellCount) * 4u); !st.ok()) return st;
    m.userMaskSet = true;
    return Status::success();
}

// ---------------------------------------------------------------------------
// Recording (mode 1)
// ---------------------------------------------------------------------------
Status VkNfsSession::recordBeginStep(VkCommandBuffer cmd) {
    Impl& m = *impl_;
    m.recordInit(cmd);
    if (auto st = m.recordScene(cmd); !st.ok()) return st;
    const auto n = m.cellCount;
    if (auto st = m.run(cmd, m.k.obstacles, {m.grid(), m.obstacleSlice(), m.userMask.slice(), m.solid.slice()}, nullptr, 0, n);
        !st.ok()) {
        return st;
    }
    m.barrier(cmd);
    if (auto st = m.run(cmd, m.k.stencil, {m.grid(), m.solid.slice(), m.stencil.slice()}, nullptr, 0, n); !st.ok()) return st;
    if (m.desc.params.vorticityEpsilon > 0.0f) {
        if (auto st = m.run(cmd, m.k.vorticity, {m.grid(), m.f(kFieldU), m.f(kFieldV), m.f(kFieldW), m.vort.slice()},
                            nullptr, 0, n);
            !st.ok()) {
            return st;
        }
    }
    m.barrier(cmd);
    if (auto st = m.run(cmd, m.k.inject,
                        {m.grid(), m.sourceSlice(), m.solid.slice(), m.f(kFieldDensity), m.f(kFieldTemperature)}, nullptr,
                        0, n);
        !st.ok()) {
        return st;
    }
    m.barrier(cmd);
    for (uint32_t c = 0; c < 3; ++c) {
        const PcComp pc{c, 0, 0, 0};
        if (auto st = m.run(cmd, m.k.forces,
                            {m.grid(), m.sourceSlice(), m.solid.slice(), m.f(kFieldDensity), m.f(kFieldTemperature),
                             m.vort.slice(), m.f(c)},
                            &pc, sizeof(pc), m.fieldCount[c]);
            !st.ok()) {
            return st;
        }
    }
    m.barrier(cmd);
    return Status::success();
}

Status VkNfsSession::recordAdvect(VkCommandBuffer cmd) {
    Impl& m = *impl_;
    const SimParams& prm = m.desc.params;
    const float dv = 1.0f / (1.0f + prm.dt * prm.velocityDissipation);
    const float dd = 1.0f / (1.0f + prm.dt * prm.densityDissipation);
    const float dT = 1.0f / (1.0f + prm.dt * prm.temperatureDissipation);
    const bool sl = prm.advection == AdvectionScheme::SemiLagrangian;
    const uint32_t passes = sl ? 1u : 2u;
    const uint32_t src = m.cur, dst = 1u - m.cur;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        for (uint32_t which = 0; which < 4; ++which) { // U, V, W, then density and temperature together
            const uint32_t a = which, b = which < 3u ? which : uint32_t(kFieldTemperature);
            struct {
                uint32_t which, pass, semiLagrangian;
                float decayA, decayB;
            } pc{which, pass, sl ? 1u : 0u, which < 3u ? dv : dd, dT};
            if (auto st = m.run(cmd, m.k.advect,
                                {m.grid(), m.fields[src][kFieldU].slice(), m.fields[src][kFieldV].slice(),
                                 m.fields[src][kFieldW].slice(), m.fields[src][a].slice(), m.hat[a].slice(),
                                 m.tilde[a].slice(), m.fields[dst][a].slice(), m.fields[src][b].slice(),
                                 m.hat[b].slice(), m.tilde[b].slice(), m.fields[dst][b].slice()},
                                &pc, sizeof(pc), m.fieldCount[a]);
                !st.ok()) {
                return st;
            }
        }
        m.barrier(cmd);
    }
    m.cur = dst;
    for (uint32_t c = 0; c < 4; ++c) {
        const PcComp pc{c, 0, 0, 0};
        if (auto st = m.run(cmd, m.k.boundary,
                            {m.grid(), m.obstacleSlice(), m.solid.slice(), m.f(kFieldU), m.f(kFieldV), m.f(kFieldW),
                             m.f(kFieldDensity), m.f(kFieldTemperature)},
                            &pc, sizeof(pc), c < 3 ? m.fieldCount[c] : m.cellCount);
            !st.ok()) {
            return st;
        }
    }
    m.barrier(cmd);
    return Status::success();
}

Status VkNfsSession::recordPrepareProjection(VkCommandBuffer cmd) {
    Impl& m = *impl_;
    const PcComp pc{kStatBefore, 0, 0, 0};
    if (auto st = m.run(cmd, m.k.divergence,
                        {m.grid(), m.solid.slice(), m.f(kFieldU), m.f(kFieldV), m.f(kFieldW), m.div.slice(),
                         m.stats.slice(), m.f(kFieldDensity), m.f(kFieldTemperature)},
                        &pc, sizeof(pc), m.cellCount);
        !st.ok()) {
        return st;
    }
    m.barrier(cmd);
    return Status::success();
}

Status VkNfsSession::recordSolvePressure(VkCommandBuffer cmd) {
    Impl& m = *impl_;
    switch (m.desc.solver) {
    case PressureSolver::Jacobi:
        m.recordClearPressure(cmd);
        return m.recordJacobi(cmd, m.desc.iterations);
    case PressureSolver::RedBlackGaussSeidel: {
        m.recordClearPressure(cmd);
        for (uint32_t it = 0; it < m.desc.iterations; ++it) {
            for (uint32_t color = 0; color < 2; ++color) {
                struct {
                    uint32_t color;
                    float omega;
                    uint32_t pad0, pad1;
                } pc{color, 1.0f, 0, 0};
                if (auto st = m.run(cmd, m.k.rbgs, {m.grid(), m.stencil.slice(), m.div.slice(), m.p[0].slice()}, &pc,
                                    sizeof(pc), m.cellCount);
                    !st.ok()) {
                    return st;
                }
                m.barrier(cmd);
            }
        }
        return Status::success();
    }
    case PressureSolver::Neural: {
        if (!m.hasPressure) return Status::error(StatusCode::InvalidArgument, "recordSolvePressure: no pressure model");
        m.stamp(cmd, 0);
        const PcComp init{kStatBefore, 0, 0, 0};
        if (auto st = m.run(cmd, m.k.pyramidInit,
                            {m.grid(), m.solid.slice(), m.div.slice(), m.stats.slice(), m.pyrDiv.slice(), m.pyrSolid.slice()},
                            &init, sizeof(init), m.cellCount);
            !st.ok()) {
            return st;
        }
        m.barrier(cmd);
        const PyramidLayout layout = makePyramidLayout(m.dims, m.levels);
        for (uint32_t l = 1; l < layout.levels; ++l) {
            const PcComp pc{l, 0, 0, 0};
            if (auto st = m.run(cmd, m.k.pyramidDown, {m.grid(), m.pyrDiv.slice(), m.pyrSolid.slice()}, &pc, sizeof(pc),
                                layout.info[l].dims.cellCount());
                !st.ok()) {
                return st;
            }
            m.barrier(cmd);
        }
        m.stamp(cmd, 1);
        if (m.neuralPath == NeuralInferPath::Batch) {
            struct {
                uint32_t F, pad0, pad1, pad2;
            } fpc{featureCount(layout.levels), 0, 0, 0};
            if (auto st = m.run(cmd, m.k.features, {m.grid(), m.pyrDiv.slice(), m.pyrSolid.slice(), m.features.slice()},
                                &fpc, sizeof(fpc), m.cellCount);
                !st.ok()) {
                return st;
            }
            m.barrier(cmd);
            m.stamp(cmd, 2);
            if (auto st = m.pressureNet->recordInfer(cmd, m.features.slice(), m.q.slice(), m.cellCount,
                                                     m.desc.useEmaWeights, 0);
                !st.ok()) {
                return st;
            }
            m.barrier(cmd);
            m.stamp(cmd, 3);
            struct {
                float outputScale;
                uint32_t statSlot, pad0, pad1;
            } spc{m.pressureInfo.outputScale, kStatBefore, 0, 0};
            if (auto st = m.run(cmd, m.k.pressureScatter,
                                {m.grid(), m.solid.slice(), m.stats.slice(), m.q.slice(), m.p[0].slice()}, &spc,
                                sizeof(spc), m.cellCount);
                !st.ok()) {
                return st;
            }
        } else {
            struct {
                float outputScale;
                uint32_t networkId, statSlot, pad0;
            } pc{m.pressureInfo.outputScale, 0, kStatBefore, 0};
            const auto net = inlineNetworkBindings(*m.pressureNet, m.desc.useEmaWeights, m.dummy.slice());
            const std::array<BufferSlice, 15> bufs{m.grid(),           m.solid.slice(), m.stats.slice(),
                                                   m.pyrDiv.slice(),   m.pyrSolid.slice(), m.p[0].slice(),
                                                   m.pressureDesc.slice(), net[0],      net[1],
                                                   net[2],             net[3],          net[4],
                                                   net[5],             net[6],          net[7]};
            m.stamp(cmd, 2);
            if (auto st = recordKernel(cmd, m.k.pressureNn, bufs, &pc, sizeof(pc), m.cellCount); !st.ok()) return st;
            m.barrier(cmd);
            m.stamp(cmd, 3);
        }
        m.barrier(cmd);
        m.stamp(cmd, 4);
        m.pCur = 0;
        auto pst = m.recordJacobi(cmd, m.desc.polishIterations);
        m.stamp(cmd, 5);
        return pst;
    }
    case PressureSolver::Pcg:
        break;
    }
    return Status::error(StatusCode::Unsupported, "recordSolvePressure: solver not available on the GPU");
}

Status VkNfsSession::recordProject(VkCommandBuffer cmd) {
    Impl& m = *impl_;
    for (uint32_t c = 0; c < 3; ++c) {
        const PcComp pc{c, 0, 0, 0};
        if (auto st = m.run(cmd, m.k.project, {m.grid(), m.solid.slice(), m.p[m.pCur].slice(), m.f(c)}, &pc, sizeof(pc),
                            m.fieldCount[c]);
            !st.ok()) {
            return st;
        }
    }
    m.barrier(cmd);
    for (uint32_t c = 0; c < 3; ++c) {
        const PcComp pc{c, 0, 0, 0};
        if (auto st = m.run(cmd, m.k.boundary,
                            {m.grid(), m.obstacleSlice(), m.solid.slice(), m.f(kFieldU), m.f(kFieldV), m.f(kFieldW),
                             m.f(kFieldDensity), m.f(kFieldTemperature)},
                            &pc, sizeof(pc), m.fieldCount[c]);
            !st.ok()) {
            return st;
        }
    }
    m.barrier(cmd);
    const PcComp pc{kStatAfter, 0, 0, 0};
    if (auto st = m.run(cmd, m.k.divergence,
                        {m.grid(), m.solid.slice(), m.f(kFieldU), m.f(kFieldV), m.f(kFieldW), m.divAfter.slice(),
                         m.stats.slice(), m.f(kFieldDensity), m.f(kFieldTemperature)},
                        &pc, sizeof(pc), m.cellCount);
        !st.ok()) {
        return st;
    }
    m.barrier(cmd);
    return Status::success();
}

// ---------------------------------------------------------------------------
// Recording (mode 2)
// ---------------------------------------------------------------------------
Status VkNfsSession::recordLatentStep(VkCommandBuffer cmd) {
    Impl& m = *impl_;
    if (!m.hasLatent) return Status::error(StatusCode::InvalidArgument, "recordLatentStep: no latent model");
    const auto transitions = latentTransitions(m.latentInfo, m.desc.params.dt, m.latentPending);
    if (!transitions.ok()) return transitions.status();
    m.recordInit(cmd);
    if (auto st = m.recordScene(cmd); !st.ok()) return st;
    struct {
        uint32_t latentDim, networkId;
        float clampMargin, pad0;
        float controls[8];
    } pc{m.latentK, 0, m.latentInfo.clampMargin, 0.0f, {}};
    const auto cv = m.controls.values();
    for (uint32_t j = 0; j < kLatentControlDim; ++j) pc.controls[j] = cv[j];
    const auto net = inlineNetworkBindings(*m.stepper, m.desc.useEmaWeights, m.dummy.slice());
    const std::array<BufferSlice, 11> bufs{m.latentStats.slice(), m.latentZ.slice(), m.stepperDesc.slice(),
                                           net[0], net[1], net[2], net[3], net[4], net[5], net[6], net[7]};
    for (uint32_t i = 0; i < transitions.value(); ++i) {
        if (auto st = recordKernel(cmd, m.k.latentStep, bufs, &pc, sizeof(pc), 1); !st.ok()) return st;
        m.barrier(cmd);
    }
    struct {
        uint32_t stateSize, latentDim, pad0, pad1;
    } dpc{static_cast<uint32_t>(m.latentS), m.latentK, 0, 0};
    if (auto st = m.run(cmd, m.k.latentDecode, {m.latentMean.slice(), m.latentBasis.slice(), m.latentZ.slice(), m.latentX.slice()},
                        &dpc, sizeof(dpc), m.latentS);
        !st.ok()) {
        return st;
    }
    m.barrier(cmd);
    const GridDims ld = m.latentInfo.latentDims;
    struct {
        uint32_t lnx, lny, lnz;
        float densityScale, velocityScale;
        uint32_t pad0, pad1, pad2;
    } upc{ld.nx, ld.ny, ld.nz, m.latentInfo.densityScale, m.latentInfo.velocityScale, 0, 0, 0};
    if (auto st = m.run(cmd, m.k.latentUpsample, {m.grid(), m.latentX.slice(), m.f(kFieldDensity), m.cellVel.slice()},
                        &upc, sizeof(upc), m.cellCount);
        !st.ok()) {
        return st;
    }
    m.barrier(cmd);
    return Status::success();
}

Status VkNfsSession::recordStep(VkCommandBuffer cmd) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNfsSession: uninitialized");
    if (impl_->desc.mode == SimMode::NeuralLatentFluid) {
        if (auto st = recordLatentStep(cmd); !st.ok()) return st;
    } else {
        if (auto st = recordBeginStep(cmd); !st.ok()) return st;
        if (auto st = recordAdvect(cmd); !st.ok()) return st;
        if (auto st = recordPrepareProjection(cmd); !st.ok()) return st;
        if (auto st = recordSolvePressure(cmd); !st.ok()) return st;
        if (auto st = recordProject(cmd); !st.ok()) return st;
    }
    endStep();
    return Status::success();
}

void VkNfsSession::endStep() noexcept {
    impl_->time += impl_->desc.params.dt;
    ++impl_->frame;
}

// ---------------------------------------------------------------------------
// Synchronous helpers
// ---------------------------------------------------------------------------
Status VkNfsSession::step(VkQueue queue, VkCommandPool pool, uint32_t steps) {
    Status rec = Status::success();
    if (auto st = submitOneShot(impl_->ctx, queue, pool,
                                [&](VkCommandBuffer cmd) {
                                    for (uint32_t i = 0; i < steps && rec.ok(); ++i) rec = recordStep(cmd);
                                });
        !st.ok()) {
        return st;
    }
    return rec.ok() ? checkState(queue, pool) : rec;
}

Status VkNfsSession::checkState(VkQueue queue, VkCommandPool pool) const {
    const Impl& m = *impl_;
    if (m.pendingInit) return Status::success(); // nothing computed yet
    GpuStepStats s{};
    if (auto st = downloadBytes(m.ctx, queue, pool, m.stats, &s, sizeof(s)); !st.ok()) return st;
    return checkStepStats(s);
}

Status VkNfsSession::uploadState(VkQueue queue, VkCommandPool pool, const FluidState& s) {
    Impl& m = *impl_;
    if (!s.matches(m.dims)) return Status::error(StatusCode::InvalidArgument, "uploadState: state does not match the grid");
    if (!isFinite(s)) return Status::error(StatusCode::InvalidArgument, "uploadState: the state has a non-finite value");
    if (m.pendingInit) {
        // Clear everything else (second state copy, pressure) first.
        if (auto st = submitOneShot(m.ctx, queue, pool, [&](VkCommandBuffer cmd) {
                m.recordInit(cmd);
                m.ctx.barrierTransferToCompute(cmd);
            });
            !st.ok()) {
            return st;
        }
    }
    const std::vector<float>* src[5] = {&s.u, &s.v, &s.w, &s.density, &s.temperature};
    for (uint32_t fi = 0; fi < 5; ++fi) {
        if (auto st = uploadBytes(m.ctx, queue, pool, m.fields[m.cur][fi], src[fi]->data(), uint64_t(m.fieldCount[fi]) * 4u);
            !st.ok()) {
            return st;
        }
    }
    return Status::success();
}

Status VkNfsSession::downloadState(VkQueue queue, VkCommandPool pool, FluidState& s) const {
    const Impl& m = *impl_;
    if (!s.matches(m.dims)) s.resize(m.dims);
    std::vector<float>* dst[5] = {&s.u, &s.v, &s.w, &s.density, &s.temperature};
    for (uint32_t fi = 0; fi < 5; ++fi) {
        if (auto st = downloadBytes(m.ctx, queue, pool, m.fields[m.cur][fi], dst[fi]->data(), uint64_t(m.fieldCount[fi]) * 4u);
            !st.ok()) {
            return st;
        }
    }
    return Status::success();
}

Status VkNfsSession::downloadField(VkQueue queue, VkCommandPool pool, Field field, std::vector<float>& out) const {
    const Impl& m = *impl_;
    const GpuBuffer* b = nullptr;
    uint64_t count = m.cellCount;
    switch (field) {
    case Field::U: b = &m.fields[m.cur][kFieldU]; count = m.fieldCount[kFieldU]; break;
    case Field::V: b = &m.fields[m.cur][kFieldV]; count = m.fieldCount[kFieldV]; break;
    case Field::W: b = &m.fields[m.cur][kFieldW]; count = m.fieldCount[kFieldW]; break;
    case Field::Density: b = &m.fields[m.cur][kFieldDensity]; break;
    case Field::Temperature: b = &m.fields[m.cur][kFieldTemperature]; break;
    case Field::Pressure: b = &m.p[m.pCur]; break;
    case Field::Divergence: b = &m.div; break;
    case Field::DivergenceAfter: b = &m.divAfter; break;
    case Field::CellVelocity: b = &m.cellVel; count = uint64_t(m.cellCount) * 3u; break;
    case Field::SolidId: b = &m.solid; break;
    }
    if (b == nullptr || !b->valid()) return Status::error(StatusCode::InvalidArgument, "downloadField: field not available in this mode");
    out.resize(count);
    return downloadBytes(m.ctx, queue, pool, *b, out.data(), count * 4u);
}

Status VkNfsSession::setLatent(VkQueue queue, VkCommandPool pool, std::span<const float> z) {
    Impl& m = *impl_;
    if (!m.hasLatent || z.size() < m.latentK) return Status::error(StatusCode::InvalidArgument, "setLatent: bad size");
    if (!isFinite(z.first(m.latentK))) return Status::error(StatusCode::InvalidArgument, "setLatent: non-finite value");
    if (auto st = uploadBytes(m.ctx, queue, pool, m.latentZ, z.data(), uint64_t(m.latentK) * 4u); !st.ok()) return st;
    m.pendingLatentInit = false; // after reset(), this code wins over the initial one
    return Status::success();
}

Status VkNfsSession::downloadLatent(VkQueue queue, VkCommandPool pool, std::vector<float>& z) const {
    const Impl& m = *impl_;
    if (!m.hasLatent) return Status::error(StatusCode::InvalidArgument, "downloadLatent: no latent model");
    z.resize(m.latentK);
    return downloadBytes(m.ctx, queue, pool, m.latentZ, z.data(), uint64_t(m.latentK) * 4u);
}

Status VkNfsSession::readStats(VkQueue queue, VkCommandPool pool, StepStats& out) const {
    const Impl& m = *impl_;
    out = StepStats{};
    if (m.desc.mode != SimMode::NeuralPressureProjection) return Status::success();
    GpuStepStats raw{};
    if (auto st = downloadBytes(m.ctx, queue, pool, m.stats, &raw, sizeof(raw)); !st.ok()) return st;
    std::vector<float> ids, d0, d1, p;
    if (auto st = downloadField(queue, pool, Field::SolidId, ids); !st.ok()) return st;
    if (auto st = downloadField(queue, pool, Field::Divergence, d0); !st.ok()) return st;
    if (auto st = downloadField(queue, pool, Field::DivergenceAfter, d1); !st.ok()) return st;
    if (auto st = downloadField(queue, pool, Field::Pressure, p); !st.ok()) return st;
    ObstacleField obs;
    obs.dims = m.dims;
    obs.solidId.resize(m.cellCount);
    for (uint32_t c = 0; c < m.cellCount; ++c) obs.solidId[c] = std::bit_cast<uint32_t>(ids[c]);
    obs.obstacles = m.obstacles;
    out.before = divergenceStats(d0, obs);
    out.after = divergenceStats(d1, obs);
    out.divergenceScale = raw.maxDivergenceBefore;
    out.solverIterations = m.desc.solver == PressureSolver::Neural ? m.desc.polishIterations : m.desc.iterations;
    PoissonSystem sys;
    buildPoissonSystem(m.dims, obs, m.desc.boundary.openMask(), sys);
    out.solverResidual = poissonRelativeResidual(sys, d0, p);
    return Status::success();
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------
BufferSlice VkNfsSession::velocityBuffer(uint32_t c) const noexcept {
    return c < 3 ? impl_->fields[impl_->cur][c].slice() : BufferSlice{};
}
BufferSlice VkNfsSession::densityBuffer() const noexcept { return impl_->fields[impl_->cur][kFieldDensity].slice(); }
BufferSlice VkNfsSession::temperatureBuffer() const noexcept {
    return impl_->fields[impl_->cur][kFieldTemperature].slice();
}
BufferSlice VkNfsSession::pressureBuffer() const noexcept { return impl_->p[impl_->pCur].slice(); }
BufferSlice VkNfsSession::divergenceBuffer() const noexcept { return impl_->div.slice(); }
BufferSlice VkNfsSession::solidBuffer() const noexcept { return impl_->solid.slice(); }
BufferSlice VkNfsSession::cellVelocityBuffer() const noexcept { return impl_->cellVel.slice(); }
BufferSlice VkNfsSession::statsBuffer() const noexcept { return impl_->stats.slice(); }
const VkNfsSessionCreateInfo& VkNfsSession::desc() const noexcept { return impl_->desc; }
const GridDims& VkNfsSession::dims() const noexcept { return impl_->dims; }
double VkNfsSession::time() const noexcept { return impl_->time; }
uint64_t VkNfsSession::frame() const noexcept { return impl_->frame; }
const cynnl::vk::VkNetwork* VkNfsSession::pressureNetwork() const noexcept {
    return impl_->pressureNet ? &*impl_->pressureNet : nullptr;
}
NeuralInferPath VkNfsSession::neuralInferPath() const noexcept { return impl_->neuralPath; }
void VkNfsSession::setNeuralStageProfiler(const cynnl::vk::VkTimestampProfiler* profiler, uint32_t firstQuery) noexcept {
    impl_->stageProf = profiler;
    impl_->stageQuery = firstQuery;
}
const cynnl::vk::VkNetwork* VkNfsSession::latentNetwork() const noexcept {
    return impl_->stepper ? &*impl_->stepper : nullptr;
}

} // namespace cynfs::vk
