// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/train/trainer.hpp"
#include "report.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace cynfs::train {

const char* backendName(Backend b) noexcept {
    switch (b) {
    case Backend::Auto: return "auto";
    case Backend::Cpu: return "cpu";
    case Backend::Gpu: return "gpu";
    }
    return "unknown";
}

uint32_t cynfsHash(uint32_t v) noexcept {
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

ObstacleField obstacleFieldFromIds(const GridDims& dims, std::span<const uint32_t> solidId) {
    ObstacleField f{};
    f.dims = dims;
    f.solidId.assign(solidId.begin(), solidId.end());
    return f;
}

Result<PressureDataset> generatePressureDataset(const DatasetOptions& opt, const LogFn& log) {
    if (auto st = validateDims(opt.dims); !st.ok()) return st;
    if (opt.scenes.empty() || opt.sampleEvery == 0u) {
        return Status::error(StatusCode::InvalidArgument, "generatePressureDataset: no scene / sampleEvery = 0");
    }
    PressureDataset data;
    for (size_t si = 0; si < opt.scenes.size(); ++si) {
        const SceneParams& scene = opt.scenes[si];
        const SceneFrame f0 = evaluateScene(scene, opt.dims, 0.0f);
        CpuSessionDesc desc{};
        desc.dims = opt.dims;
        desc.boundary = f0.boundary;
        desc.params = defaultSimParams(scene.preset);
        desc.solver = opt.evolveSolver == PressureSolver::Neural ? PressureSolver::Pcg : opt.evolveSolver;
        desc.iterations = opt.evolveIterations;
        desc.pcg = opt.groundTruth;
        auto sr = CpuNfsSession::create(desc);
        if (!sr.ok()) return sr.status();
        CpuNfsSession& sess = sr.value();
        const uint32_t total = opt.warmupSteps + opt.steps;
        for (uint32_t t = 0; t < total; ++t) {
            const SceneFrame f = evaluateScene(scene, opt.dims, sess.time());
            if (auto st = detail::applyScene(sess, f); !st.ok()) return st;
            sess.beginStep();
            sess.advect();
            sess.prepareProjection();
            const bool keep = t >= opt.warmupSteps && ((t - opt.warmupSteps) % opt.sampleEvery) == 0u &&
                              sess.lastStats().divergenceScale > 1e-6;
            bool solved = false;
            if (keep) {
                PressureSample s{};
                s.dims = opt.dims;
                s.boundary = f.boundary;
                s.solidId = sess.obstacles().solidId;
                s.divergence.assign(sess.divergence().begin(), sess.divergence().end());
                s.pressureGT.assign(s.divergence.size(), 0.0f);
                const PressureSolveResult r = solvePcg(sess.poisson(), s.divergence, s.pressureGT, opt.groundTruth);
                if (r.diverged) {
                    return Status::error(StatusCode::OutOfRange, "generatePressureDataset: no ground truth, the PCG "
                                         "diverged (scene " + std::to_string(si) + ", step " + std::to_string(t) + ")");
                }
                if (desc.solver == PressureSolver::Pcg) {
                    std::copy(s.pressureGT.begin(), s.pressureGT.end(), sess.mutablePressure().begin());
                    solved = true;
                }
                if (log) {
                    log("  scene " + std::to_string(si) + " (" + scenePresetName(scene.preset) + ") step " +
                        std::to_string(t) + ": max|div| " + std::to_string(sess.lastStats().divergenceScale) +
                        ", PCG " + std::to_string(r.iterations) + " it, rel. residual " +
                        std::to_string(r.relativeResidual));
                }
                data.samples.push_back(std::move(s));
            }
            if (!solved) {
                if (auto st = sess.solvePressure(); !st.ok()) return st;
            }
            sess.project();
            sess.endStep();
        }
    }
    if (data.samples.empty()) {
        return Status::error(StatusCode::InvalidArgument, "generatePressureDataset: no sample recorded");
    }
    return data;
}

float computeOutputScale(const PressureDataset& data) {
    double sum = 0.0;
    uint64_t n = 0;
    for (const PressureSample& s : data.samples) {
        const ObstacleField obs = obstacleFieldFromIds(s.dims, s.solidId);
        const float sc = divergenceScale(s.divergence, obs);
        if (!(sc > 0.0f)) continue;
        for (size_t c = 0; c < s.pressureGT.size(); ++c) {
            if (s.solidId[c] != 0u) continue;
            const double q = double(s.pressureGT[c]) / sc;
            sum += q * q;
            ++n;
        }
    }
    const double k = n ? std::sqrt(sum / double(n)) : 1.0;
    return k > 1e-6 ? float(k) : 1.0f;
}

PreparedSample prepareSample(const PressureSample& s, uint32_t levels, float K) {
    PreparedSample p{};
    p.obstacles = obstacleFieldFromIds(s.dims, s.solidId);
    buildPoissonSystem(s.dims, p.obstacles, s.boundary.openMask(), p.poisson);
    buildDivergencePyramid(s.divergence, p.obstacles, levels, p.pyramid);
    const size_t n = s.dims.cellCount();
    p.dn.assign(p.pyramid.divergence.begin(), p.pyramid.divergence.begin() + static_cast<std::ptrdiff_t>(n));
    p.qGT.assign(n, 0.0f);
    const float inv = p.pyramid.scale > 0.0f ? 1.0f / (p.pyramid.scale * K) : 0.0f;
    for (size_t c = 0; c < n; ++c) p.qGT[c] = s.solidId[c] != 0u ? 0.0f : s.pressureGT[c] * inv;
    return p;
}

PressureEvalReport evaluatePressureModel(const PressureDataset& data, const NfsModel& model, uint32_t polish,
                                         uint32_t refIters, float omega, bool fp16) {
    PressureEvalReport rep{};
    rep.referenceIterations = refIters;
    if (!model.hasPressure || data.samples.empty()) return rep;
    CpuPressurePredictor pred;
    for (const PressureSample& s : data.samples) {
        const ObstacleField obs = obstacleFieldFromIds(s.dims, s.solidId);
        PoissonSystem sys;
        buildPoissonSystem(s.dims, obs, s.boundary.openMask(), sys);
        const size_t n = s.dims.cellCount();
        std::vector<float> p(n, 0.0f), scratch(n, 0.0f);
        pred.predict(model.pressureNet, model.pressure, obs, s.boundary, s.divergence, p, fp16);
        rep.neuralOnlyResidual += poissonRelativeResidual(sys, s.divergence, p);
        rep.neuralResidual += solveJacobi(sys, s.divergence, p, scratch, polish, omega).relativeResidual;
        std::fill(p.begin(), p.end(), 0.0f);
        rep.jacobiSameResidual += solveJacobi(sys, s.divergence, p, scratch, polish, omega).relativeResidual;
        std::fill(p.begin(), p.end(), 0.0f);
        rep.jacobiRefResidual += solveJacobi(sys, s.divergence, p, scratch, refIters, omega).relativeResidual;
    }
    const double inv = 1.0 / double(data.samples.size());
    rep.neuralResidual *= inv;
    rep.neuralOnlyResidual *= inv;
    rep.jacobiSameResidual *= inv;
    rep.jacobiRefResidual *= inv;
    return rep;
}

} // namespace cynfs::train
