// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/train/trainer.hpp"
#include "report.hpp"

#include "cynnl/core/network.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

namespace cynfs::train {

using detail::finishReport;
using detail::fmt;

#if !(CYNFS_HAS_VULKAN && CYNFS_HAS_VK_HEADLESS)
bool gpuTrainingAvailable() noexcept { return false; }
#endif

Result<TrainReport> trainPressureModel(const PressureDataset& data, const PressureTrainOptions& opt, NfsModel& model,
                                       const LogFn& log) {
#if CYNFS_HAS_VULKAN && CYNFS_HAS_VK_HEADLESS
    if (opt.backend == Backend::Gpu || (opt.backend == Backend::Auto && gpuTrainingAvailable())) {
        auto r = trainPressureModelGpu(data, opt, model, log);
        if (r.ok() || opt.backend == Backend::Gpu) return r;
        if (log) log("GPU training unavailable (" + r.status().message + "), falling back to the CPU");
    }
#else
    if (opt.backend == Backend::Gpu) {
        return Status::error(StatusCode::Unsupported, "trainPressureModel: built without Vulkan (CYNFS_ENABLE_VULKAN=OFF)");
    }
#endif
    return trainPressureModelCpu(data, opt, model, log);
}

Status initPressureModel(const PressureDataset& data, const PressureTrainOptions& opt, NfsModel& model) {
    const cynnl::NetworkConfig cfg = makePressureNetworkConfig(opt.preset, opt.pyramidLevels, opt.seed, opt.learningRate);
    const bool reuse = model.hasPressure && model.pressure.pyramidLevels == opt.pyramidLevels &&
                       cynnl::checkCompatible(model.pressureNet.config(), cfg).ok();
    if (!reuse) {
        auto net = cynnl::CpuNetwork::create(cfg);
        if (!net.ok()) return net.status();
        model.pressureNet = std::move(net.value());
        model.pressure.outputScale = computeOutputScale(data);
    }
    model.pressure.pyramidLevels = opt.pyramidLevels;
    model.pressure.preset = opt.preset;
    model.pressure.defaultPolishIterations = opt.polishIterations;
    model.pressure.divergenceWeight = opt.loss.divergenceWeight;
    model.pressure.trainedDims = data.samples.front().dims;
    model.hasPressure = true;
    return Status::success();
}

Result<TrainReport> trainPressureModelCpu(const PressureDataset& data, const PressureTrainOptions& opt, NfsModel& model,
                                          const LogFn& log) {
    if (data.samples.empty() || opt.batchSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "trainPressureModelCpu: empty dataset or batch");
    }
    if (auto st = initPressureModel(data, opt, model); !st.ok()) return st;
    const float K = model.pressure.outputScale;
    const uint32_t F = featureCount(opt.pyramidLevels);
    cynnl::CpuNetwork& net = model.pressureNet;
    TrainReport rep{};
    rep.backend = "cpu";
    std::vector<PhysicsLossTerms> terms;
    std::vector<float> features, q, grad, bIn, bGrad;
    cynnl::Rng rng(opt.seed ^ 0xC0FFEEull);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < opt.steps; ++step) {
        const PressureSample& s = data.samples[rng.nextU32() % data.samples.size()];
        const PreparedSample ps = prepareSample(s, opt.pyramidLevels, K);
        const uint32_t n = static_cast<uint32_t>(s.dims.cellCount());
        features.resize(size_t(n) * F);
        q.resize(n);
        grad.resize(n);
        computeFeatures(ps.pyramid, s.boundary, features);
        net.infer(features, q, n, /*useEma=*/false, cynnl::CpuPrecisionMode::Fp32, 0);
        const PhysicsLossTerms lt = physicsLoss(ps.poisson, q, ps.qGT, ps.dn, K, opt.loss, grad);
        terms.push_back(lt);
        rep.lossCurve.push_back(float(lt.total));
        const uint32_t B = std::min(opt.batchSize, n);
        bIn.resize(size_t(B) * F);
        bGrad.resize(B);
        const uint32_t seed = uint32_t(opt.seed) + step * 7919u;
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t c = batchCell(seed, i, n);
            std::copy_n(features.begin() + std::ptrdiff_t(size_t(c) * F), F, bIn.begin() + std::ptrdiff_t(size_t(i) * F));
            bGrad[i] = grad[c];
        }
        auto r = net.trainStepFromOutputGrad(bIn, bGrad, B, 0, float(n) / float(B), float(lt.total));
        if (!r.ok() && r.status().code != StatusCode::OutOfRange) return r.status();
        if (log && (step % std::max(1u, opt.logEvery) == 0u || step + 1 == opt.steps)) {
            log("  [cpu] step " + std::to_string(step) + "  loss " + fmt(lt.total) + "  (L2 " + fmt(lt.l2) +
                ", div " + fmt(lt.divergence) + ")");
        }
    }
    rep.steps = opt.steps;
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    finishReport(rep, terms);
    return rep;
}

// ---------------------------------------------------------------------------------------------
// Mode 2
// ---------------------------------------------------------------------------------------------
Result<LatentTrainReport> trainLatentModel(const LatentDatasetOptions& dopt, const LatentTrainOptions& topt,
                                           NfsModel& model, const LogFn& log) {
    if (auto st = validateDims(dopt.latentDims); !st.ok()) return st;
    if (dopt.scenes.empty() || dopt.frames < 4u || dopt.stepsPerFrame == 0u) {
        return Status::error(StatusCode::InvalidArgument, "trainLatentModel: need scenes, >= 4 frames and >= 1 step per frame");
    }
    if (topt.latentDim == 0u || topt.latentDim > kMaxLatentDim) {
        return Status::error(StatusCode::InvalidArgument, "trainLatentModel: latentDim out of range");
    }
    const GridDims d = dopt.latentDims;
    const uint64_t S = d.cellCount() * kLatentChannels;
    const uint32_t frames = dopt.frames;
    const uint32_t scenes = static_cast<uint32_t>(dopt.scenes.size());
    std::vector<float> snaps(size_t(scenes) * frames * S);
    std::vector<LatentControls> controls(size_t(scenes) * frames);
    float maxDensity = 1e-3f, maxVel = 1e-3f;
    const float stepDt = defaultSimParams(dopt.scenes.front().preset).dt;
    for (uint32_t si = 0; si < scenes; ++si) {
        const SceneParams& sp = dopt.scenes[si];
        const SceneFrame f0 = evaluateScene(sp, d, 0.0f);
        CpuSessionDesc desc{};
        desc.dims = d;
        desc.boundary = f0.boundary;
        desc.params = defaultSimParams(sp.preset);
        desc.params.dt = stepDt; // one transition = the same time in every scene
        desc.solver = dopt.solver;
        desc.iterations = dopt.solverIterations;
        auto sr = CpuNfsSession::create(desc);
        if (!sr.ok()) return sr.status();
        CpuNfsSession& sess = sr.value();
        auto advance = [&]() -> Status {
            const SceneFrame f = evaluateScene(sp, d, sess.time());
            if (auto st = detail::applyScene(sess, f); !st.ok()) return st;
            return sess.step();
        };
        for (uint32_t i = 0; i < dopt.warmupSteps; ++i) {
            if (auto st = advance(); !st.ok()) return st;
        }
        for (uint32_t fr = 0; fr < frames; ++fr) {
            const size_t idx = size_t(si) * frames + fr;
            packLatentState(sess.state(), 1.0f, 1.0f, std::span<float>(snaps).subspan(idx * S, S));
            controls[idx] = evaluateScene(sp, d, sess.time()).controls;
            for (uint64_t c = 0; c < d.cellCount(); ++c) {
                maxDensity = std::max(maxDensity, snaps[idx * S + 4 * c]);
                for (uint32_t k = 1; k < 4; ++k) maxVel = std::max(maxVel, std::fabs(snaps[idx * S + 4 * c + k]));
            }
            for (uint32_t k = 0; k < dopt.stepsPerFrame; ++k) {
                if (auto st = advance(); !st.ok()) return st;
            }
        }
        if (log) log("  latent scene " + std::to_string(si) + " (" + scenePresetName(sp.preset) + "): " +
                     std::to_string(frames) + " frames simulated");
    }
    // Normalise the channels.
    for (size_t i = 0; i < snaps.size(); i += 4) {
        snaps[i] /= maxDensity;
        snaps[i + 1] /= maxVel;
        snaps[i + 2] /= maxVel;
        snaps[i + 3] /= maxVel;
    }
    const uint32_t T = scenes * frames;
    LatentBasis basis;
    if (auto st = buildPcaBasis(snaps, T, S, topt.latentDim, basis); !st.ok()) return st;
    const uint32_t K = basis.latentDim;

    LatentTrainReport rep{};
    rep.snapshots = T;
    rep.latentDim = K;
    // Latent codes and transition statistics.
    std::vector<float> z(size_t(T) * K), xr(S);
    double errNum = 0.0, errDen = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
        auto x = std::span<const float>(snaps).subspan(size_t(t) * S, S);
        encodeLatent(basis, x, std::span<float>(z).subspan(size_t(t) * K, K));
        decodeLatent(basis, std::span<const float>(z).subspan(size_t(t) * K, K), xr);
        for (uint64_t s = 0; s < S; ++s) {
            errNum += double(x[s] - xr[s]) * double(x[s] - xr[s]);
            errDen += double(x[s]) * double(x[s]);
        }
    }
    rep.pcaReconstructionError = errDen > 0.0 ? std::sqrt(errNum / errDen) : 0.0;
    std::vector<uint32_t> pairs; // index t of transitions t -> t+1 inside one scene
    std::vector<double> dsum(K, 0.0), dsum2(K, 0.0);
    for (uint32_t si = 0; si < scenes; ++si) {
        for (uint32_t fr = 0; fr + 1 < frames; ++fr) {
            const uint32_t t = si * frames + fr;
            pairs.push_back(t);
            for (uint32_t k = 0; k < K; ++k) {
                const double dz = double(z[size_t(t + 1) * K + k]) - z[size_t(t) * K + k];
                dsum[k] += dz;
                dsum2[k] += dz * dz;
            }
        }
    }
    for (uint32_t k = 0; k < K; ++k) {
        const double m = dsum[k] / pairs.size();
        basis.dStd[k] = float(std::sqrt(std::max(dsum2[k] / pairs.size() - m * m, 1e-12)) + 1e-6);
    }

    // Stepper training.
    auto netRes = cynnl::CpuNetwork::create(makeLatentStepperConfig(K, topt.hiddenWidth, topt.seed, topt.learningRate));
    if (!netRes.ok()) return netRes.status();
    cynnl::CpuNetwork stepper = std::move(netRes.value());
    const uint32_t inDim = K + kLatentControlDim;
    const uint32_t B = std::min<uint32_t>(topt.batchSize, uint32_t(pairs.size()));
    std::vector<float> in(size_t(B) * inDim), tgt(size_t(B) * K);
    cynnl::Rng rng(topt.seed);
    std::vector<PhysicsLossTerms> terms;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < topt.steps; ++step) {
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t t = pairs[rng.nextU32() % pairs.size()];
            const auto cv = controls[t].values();
            for (uint32_t k = 0; k < K; ++k) {
                const float noise = topt.inputNoise * (rng.nextUniform01() * 2.0f - 1.0f);
                in[size_t(i) * inDim + k] = z[size_t(t) * K + k] / basis.zStd[k] + noise;
                tgt[size_t(i) * K + k] = (z[size_t(t + 1) * K + k] - z[size_t(t) * K + k]) / basis.dStd[k];
            }
            for (uint32_t j = 0; j < kLatentControlDim; ++j) in[size_t(i) * inDim + K + j] = cv[j];
        }
        auto r = stepper.tryTrainStep(in, tgt, B, 0);
        if (!r.ok()) return r.status();
        PhysicsLossTerms lt{};
        lt.l2 = lt.total = r.value();
        terms.push_back(lt);
        rep.train.lossCurve.push_back(r.value());
        if (log && (step % 500u == 0u || step + 1 == topt.steps)) {
            log("  [latent] step " + std::to_string(step) + "  loss " + fmt(r.value()));
        }
    }
    rep.train.backend = "cpu";
    rep.train.steps = topt.steps;
    rep.train.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    finishReport(rep.train, terms);

    model.latent.latentDims = d;
    model.latent.latentDim = K;
    model.latent.densityScale = maxDensity;
    model.latent.velocityScale = maxVel;
    model.latent.transitionDt = stepDt * float(dopt.stepsPerFrame);
    model.basis = std::move(basis);
    model.stepper = std::move(stepper);
    model.hasLatent = true;

    // Free rollout of the first scene, compared on the normalised density channel.
    {
        std::vector<float> zr(z.begin(), z.begin() + K);
        std::vector<float> dec(S);
        double num = 0.0, den = 0.0;
        for (uint32_t fr = 1; fr < frames; ++fr) {
            latentStep(model.stepper, model.latent, model.basis, zr, controls[fr - 1]);
            decodeLatent(model.basis, zr, dec);
            const float* ref = snaps.data() + size_t(fr) * S;
            for (uint64_t c = 0; c < d.cellCount(); ++c) {
                const double e = double(std::max(dec[4 * c], 0.0f)) - ref[4 * c];
                num += e * e;
                den += double(ref[4 * c]) * ref[4 * c];
            }
        }
        rep.rolloutError = den > 0.0 ? std::sqrt(num / den) : 0.0;
    }
    return rep;
}

} // namespace cynfs::train
