// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/cpu_session.hpp"

#include "cynfs/core/latent.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace cynfs {

float CpuPressurePredictor::predict(const cynnl::CpuNetwork& net, const PressureModelInfo& info,
                                    const ObstacleField& obs, const DomainBoundary& boundary,
                                    std::span<const float> div, std::span<float> p, bool fp16, bool useEma) {
    buildDivergencePyramid(div, obs, info.pyramidLevels, pyramid_);
    const size_t n = obs.dims.cellCount();
    const float s = pyramid_.scale;
    if (!(s > 0.0f && std::isfinite(s))) {
        std::fill(p.begin(), p.end(), 0.0f);
        return 0.0f;
    }
    const uint32_t F = featureCount(pyramid_.layout.levels);
    features_.resize(n * F);
    q_.resize(n);
    computeFeatures(pyramid_, boundary, features_);
    net.infer(features_, q_, static_cast<uint32_t>(n), useEma,
              fp16 ? cynnl::CpuPrecisionMode::Fp16Emulated : cynnl::CpuPrecisionMode::Fp32, 0);
    const float k = s * info.outputScale;
    for (size_t c = 0; c < n; ++c) p[c] = obs.solidId[c] != 0u ? 0.0f : q_[c] * k;
    return s;
}

struct CpuNfsSession::Impl {
    CpuSessionDesc desc{};
    const NfsModel* model = nullptr;
    FluidState state, next, hat, tilde;
    ObstacleField obstacles;
    PoissonSystem poisson;
    std::vector<ObstacleDesc> obstacleDescs;
    std::vector<SourceDesc> sources;
    std::vector<uint8_t> userMask;
    std::vector<float> div, p, scratch, vort;
    CpuPressurePredictor predictor;
    StepStats stats{};
    double time = 0.0; // a float loses 1/60 s steps after a few hours
    uint64_t frame = 0;
    // Mode 2
    std::vector<float> z;
    LatentControls controls{};
    std::vector<float> cellVel;
    double latentPending = 0.0; // see latentTransitions

    void resetState() {
        state.resize(desc.dims);
        if (desc.boundary.faces[0] == BoundaryType::Inflow) {
            std::fill(state.u.begin(), state.u.end(), desc.boundary.inflowVelocity.x);
        }
        const size_t n = desc.dims.cellCount();
        div.assign(n, 0.0f);
        p.assign(n, 0.0f);
        stats = StepStats{};
        latentPending = 0.0;
        time = 0.0;
        frame = 0;
        if (desc.mode == SimMode::NeuralLatentFluid) {
            const LatentBasis& b = model->basis;
            z.assign(b.latentDim, 0.0f);
            encodeLatent(b, std::vector<float>(b.stateSize, 0.0f), z);
            cellVel.assign(n * 3u, 0.0f);
        }
    }
};

CpuNfsSession::CpuNfsSession() = default;
CpuNfsSession::~CpuNfsSession() = default;
CpuNfsSession::CpuNfsSession(CpuNfsSession&&) noexcept = default;
CpuNfsSession& CpuNfsSession::operator=(CpuNfsSession&&) noexcept = default;

Result<CpuNfsSession> CpuNfsSession::create(const CpuSessionDesc& desc, const NfsModel* model) {
    if (auto st = validateDims(desc.dims); !st.ok()) return st;
    if (auto st = validateBoundary(desc.boundary); !st.ok()) return st;
    if (auto st = validateParams(desc.params); !st.ok()) return st;
    if (desc.mode == SimMode::NeuralPressureProjection && desc.solver == PressureSolver::Neural &&
        (model == nullptr || !model->hasPressure)) {
        return Status::error(StatusCode::InvalidArgument, "CpuNfsSession: the neural solver needs a pressure model");
    }
    if (desc.mode == SimMode::NeuralLatentFluid && (model == nullptr || !model->hasLatent)) {
        return Status::error(StatusCode::InvalidArgument, "CpuNfsSession: the latent mode needs a latent model");
    }
    if (model != nullptr) {
        if (auto st = validateModel(*model); !st.ok()) return st;
    }
    CpuNfsSession s;
    s.impl_ = std::make_unique<Impl>();
    Impl& m = *s.impl_;
    m.desc = desc;
    m.model = model;
    m.next.resize(desc.dims);
    m.hat.resize(desc.dims);
    m.tilde.resize(desc.dims);
    m.scratch.assign(desc.dims.cellCount(), 0.0f);
    m.resetState();
    if (auto st = buildObstacleField(desc.dims, {}, {}, m.obstacles); !st.ok()) return st;
    buildPoissonSystem(desc.dims, m.obstacles, desc.boundary.openMask(), m.poisson);
    return s;
}

void CpuNfsSession::reset() { impl_->resetState(); }

Status CpuNfsSession::setSources(std::span<const SourceDesc> sources) {
    if (auto st = validateSources(sources); !st.ok()) return st;
    impl_->sources.assign(sources.begin(), sources.end());
    return Status::success();
}
Status CpuNfsSession::setObstacles(std::span<const ObstacleDesc> obstacles) {
    if (auto st = validateObstacles(obstacles); !st.ok()) return st;
    impl_->obstacleDescs.assign(obstacles.begin(), obstacles.end());
    return Status::success();
}
Status CpuNfsSession::setUserObstacleMask(std::span<const uint8_t> mask) {
    if (!mask.empty() && mask.size() < impl_->desc.dims.cellCount()) {
        return Status::error(StatusCode::InvalidArgument, "setUserObstacleMask: mask smaller than the grid");
    }
    impl_->userMask.assign(mask.begin(), mask.end());
    return Status::success();
}
Status CpuNfsSession::setBoundary(const DomainBoundary& boundary) {
    if (auto st = validateBoundary(boundary); !st.ok()) return st;
    impl_->desc.boundary = boundary;
    return Status::success();
}
Status CpuNfsSession::setParams(const SimParams& params) {
    if (auto st = validateParams(params); !st.ok()) return st;
    impl_->desc.params = params;
    return Status::success();
}
Status CpuNfsSession::setLatentControls(const LatentControls& c) {
    if (auto st = validateLatentControls(c); !st.ok()) return st;
    impl_->controls = c;
    return Status::success();
}

Status CpuNfsSession::setSolver(PressureSolver solver, uint32_t iterations, uint32_t polish) {
    if (solver == PressureSolver::Neural && (impl_->model == nullptr || !impl_->model->hasPressure)) {
        return Status::error(StatusCode::InvalidArgument, "setSolver: the neural solver needs a pressure model");
    }
    impl_->desc.solver = solver;
    impl_->desc.iterations = iterations;
    impl_->desc.polishIterations = polish;
    return Status::success();
}

void CpuNfsSession::beginStep() {
    Impl& m = *impl_;
    // No error possible here: the setters checked the scene.
    (void)buildObstacleField(m.desc.dims, m.obstacleDescs, m.userMask, m.obstacles);
    buildPoissonSystem(m.desc.dims, m.obstacles, m.desc.boundary.openMask(), m.poisson);
    (void)applySourcesAndForces(m.state, m.obstacles, m.sources, m.desc.params, m.vort);
}

void CpuNfsSession::advect() {
    Impl& m = *impl_;
    advectState(m.state, m.next, m.desc.params, m.hat, m.tilde);
    std::swap(m.state, m.next);
    enforceVelocityBoundaries(m.state, m.obstacles, m.desc.boundary);
    zeroScalarsInSolids(m.state, m.obstacles);
}

void CpuNfsSession::prepareProjection() {
    Impl& m = *impl_;
    computeDivergence(m.state, m.obstacles, m.div);
    m.stats.before = divergenceStats(m.div, m.obstacles);
    m.stats.divergenceScale = m.stats.before.maxAbs;
}

Status CpuNfsSession::solvePressure() {
    Impl& m = *impl_;
    std::fill(m.p.begin(), m.p.end(), 0.0f);
    PressureSolveResult r{};
    switch (m.desc.solver) {
    case PressureSolver::Jacobi:
        r = solveJacobi(m.poisson, m.div, m.p, m.scratch, m.desc.iterations, m.desc.params.jacobiOmega);
        break;
    case PressureSolver::RedBlackGaussSeidel:
        r = solveRedBlackGaussSeidel(m.poisson, m.div, m.p, m.desc.iterations, 1.0f);
        break;
    case PressureSolver::Pcg:
        r = solvePcg(m.poisson, m.div, m.p, m.desc.pcg);
        break;
    case PressureSolver::Neural: {
        if (m.model == nullptr || !m.model->hasPressure) {
            return Status::error(StatusCode::InvalidArgument, "solvePressure: no pressure model");
        }
        (void)m.predictor.predict(m.model->pressureNet, m.model->pressure, m.obstacles, m.desc.boundary, m.div, m.p,
                                  m.desc.fp16Emulation);
        r = solveJacobi(m.poisson, m.div, m.p, m.scratch, m.desc.polishIterations, m.desc.params.jacobiOmega);
        break;
    }
    }
    m.stats.solverIterations = r.iterations;
    m.stats.solverResidual = r.relativeResidual;
    if (r.diverged || !std::isfinite(r.relativeResidual)) {
        return Status::error(StatusCode::OutOfRange, "solvePressure: the pressure solver diverged; the fields hold "
                                                     "values it cannot use (see reset())");
    }
    return Status::success();
}

void CpuNfsSession::project() {
    Impl& m = *impl_;
    subtractPressureGradient(m.state, m.obstacles, m.desc.boundary, m.p);
    enforceVelocityBoundaries(m.state, m.obstacles, m.desc.boundary);
    computeDivergence(m.state, m.obstacles, m.scratch);
    m.stats.after = divergenceStats(m.scratch, m.obstacles);
}

Status CpuNfsSession::step() {
    Impl& m = *impl_;
    if (m.desc.mode == SimMode::NeuralLatentFluid) {
        const auto count = latentTransitions(m.model->latent, m.desc.params.dt, m.latentPending);
        if (!count.ok()) return count.status();
        for (uint32_t i = 0; i < count.value(); ++i) {
            latentStep(m.model->stepper, m.model->latent, m.model->basis, m.z, m.controls, m.desc.fp16Emulation);
        }
        decodeLatentToGrid(m.model->latent, m.model->basis, m.z, m.desc.dims, m.state.density, m.cellVel);
    } else {
        beginStep();
        advect();
        prepareProjection();
        const Status solved = solvePressure();
        if (solved.code == StatusCode::InvalidArgument) return solved;
        project(); // also with the pressure of a solver that diverged: the best one it met
        endStep();
        return solved.ok() ? checkState() : solved;
    }
    endStep();
    return checkState();
}

Status CpuNfsSession::checkState() const {
    const Impl& m = *impl_;
    const bool sound = m.desc.mode == SimMode::NeuralLatentFluid
                           ? isFinite(m.z) && isFinite(m.state.density) && isFinite(m.cellVel)
                           : isFinite(m.state);
    if (sound) return Status::success();
    return Status::error(StatusCode::OutOfRange, "CpuNfsSession: the state has non-finite values (see reset())");
}

void CpuNfsSession::endStep() {
    impl_->time += impl_->desc.params.dt;
    ++impl_->frame;
}

const FluidState& CpuNfsSession::state() const noexcept { return impl_->state; }
FluidState& CpuNfsSession::mutableState() noexcept { return impl_->state; }
const ObstacleField& CpuNfsSession::obstacles() const noexcept { return impl_->obstacles; }
const PoissonSystem& CpuNfsSession::poisson() const noexcept { return impl_->poisson; }
const DomainBoundary& CpuNfsSession::boundary() const noexcept { return impl_->desc.boundary; }
const SimParams& CpuNfsSession::params() const noexcept { return impl_->desc.params; }
std::span<const float> CpuNfsSession::divergence() const noexcept { return impl_->div; }
std::span<const float> CpuNfsSession::pressure() const noexcept { return impl_->p; }
std::span<float> CpuNfsSession::mutablePressure() noexcept { return impl_->p; }
const StepStats& CpuNfsSession::lastStats() const noexcept { return impl_->stats; }
double CpuNfsSession::time() const noexcept { return impl_->time; }
uint64_t CpuNfsSession::frame() const noexcept { return impl_->frame; }
const CpuSessionDesc& CpuNfsSession::desc() const noexcept { return impl_->desc; }
std::span<const float> CpuNfsSession::latent() const noexcept { return impl_->z; }
Status CpuNfsSession::setLatent(std::span<const float> z) {
    const size_t n = impl_->z.size();
    if (n == 0u || z.size() < n) return Status::error(StatusCode::InvalidArgument, "setLatent: bad size");
    if (!isFinite(z.first(n))) return Status::error(StatusCode::InvalidArgument, "setLatent: non-finite value");
    std::copy(z.begin(), z.begin() + static_cast<std::ptrdiff_t>(n), impl_->z.begin());
    return Status::success();
}
std::span<const float> CpuNfsSession::cellVelocity() const noexcept { return impl_->cellVel; }

} // namespace cynfs
